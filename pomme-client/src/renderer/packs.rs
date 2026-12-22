//! Activating a shader pack without stalling the frame: the selected pack
//! builds on a worker thread (read, translated or compiled, and its
//! pipelines made through its pipeline cache) while the frame keeps drawing
//! what it drew, vanilla or the pack before, and the build is installed at
//! the start of a frame once it is done. A build that fails logs its
//! findings and the frame draws vanilla.
//!
//! What crosses threads: the worker gets the shared [`backend::Device`],
//! the pack's path, and plain values (formats, a layout handle the renderer
//! keeps until it joins the worker); it sends back the built pack, which
//! owns pipelines and layouts and nothing the render thread is using. The
//! worker makes only shader modules, layouts and pipelines, which Vulkan
//! lets threads make at once, and a pipeline cache only it uses; memory,
//! bind groups, the queue and every frame's commands stay on the render
//! thread. A build nothing wants any more is told to stop and kept until
//! its worker ends, then freed: no worker outlives the device, and nothing
//! it made leaks.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::graph::textures::texture_format;
use super::graph::vanilla::PackGraphs;
use super::native::NativePack;
use super::pack_cache::CacheFile;
use super::pipelines::shaderpack::{CANCELLED, PackPrograms, PackRenderer};
use super::rhi::backend;
use crate::shaderpack::ShaderPack;
use crate::shaderpack::block_ids::PackBlockIds;
use crate::shaderpack::lower::{self, Limits, Lowered};

/// How long a build may run before it counts as failed. Nothing waits for
/// it, so this only reports a pack that never finishes: a translator or
/// driver stuck on it.
const BUILD_TIMEOUT: Duration = Duration::from_secs(120);
/// How long closing the client waits for a superseded build to stop.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);
/// A build worker's stack, in bytes.
const WORKER_STACK: usize = 16 << 20;

/// The pack drawing the world.
pub(super) enum Active {
    Iris(Box<IrisActive>),
    Native(Box<NativePack>),
}

/// An Iris pack drawing the world.
pub(super) struct IrisActive {
    pub files: ShaderPack,
    /// The world frame's executors, with the pack's passes and textures.
    pub graphs: PackGraphs,
    pub renderer: PackRenderer,
    /// The block ids its terrain programs read.
    pub block_ids: Arc<PackBlockIds>,
}

impl Active {
    /// Whether the pack's textures can be made at frame size `size`.
    pub fn fits(&self, device: &backend::Device, size: [u32; 2]) -> bool {
        match self {
            Self::Iris(iris) => iris.graphs.fits(device, size),
            Self::Native(native) => native.fits(device, size),
        }
    }

    fn destroy(self, device: &backend::Device) {
        match self {
            Self::Iris(mut iris) => {
                iris.graphs.destroy(device);
                iris.renderer.destroy(device);
            }
            Self::Native(native) => native.destroy(device),
        }
    }
}

/// The pack drawing, and the path and dimension it was built for.
pub(super) struct Drawing {
    pub pack: Active,
    path: PathBuf,
    dimension: Option<String>,
}

/// What a worker built.
pub(super) enum Built {
    /// An Iris pack's frame and programs for one dimension, which need the
    /// world's block ids to draw.
    Iris {
        files: Box<ShaderPack>,
        graphs: Box<PackGraphs>,
        programs: Box<PackPrograms>,
    },
    Native(Box<NativePack>),
}

impl Built {
    fn destroy(self, device: &backend::Device) {
        match self {
            Self::Iris {
                mut graphs,
                mut programs,
                ..
            } => {
                graphs.destroy(device);
                programs.destroy(device);
            }
            Self::Native(native) => native.destroy(device),
        }
    }
}

/// What a build cost, for the log.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BuildStats {
    /// The worker's time, start to finish.
    pub build: Duration,
    /// Of which making pipelines, which the pipeline cache shortens; the
    /// rest is reading and translating or compiling the pack.
    pub pipelines: Duration,
    /// Bytes of pipeline cache the build started from, and saved after.
    pub cache_loaded: usize,
    pub cache_saved: usize,
}

/// A worker's result.
struct Finished {
    built: Result<Built, String>,
    stats: BuildStats,
}

/// A build on a worker thread.
struct Job {
    receiver: Receiver<Finished>,
    worker: JoinHandle<()>,
    cancel: Arc<AtomicBool>,
    started: Instant,
    /// Frames drawn while it ran.
    frames: u32,
    /// The dimension an Iris build is for.
    dimension: Option<String>,
    /// The swapchain an Iris build's final pass draws into.
    targets: Option<backend::PipelineTargets>,
}

impl Job {
    /// Starts `work` on a new thread; it is told to stop through the flag
    /// it is given.
    fn spawn(
        dimension: Option<String>,
        targets: Option<backend::PipelineTargets>,
        work: impl FnOnce(&AtomicBool) -> Finished + Send + 'static,
    ) -> Result<Self, String> {
        let (sender, receiver) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let worker = std::thread::Builder::new()
            .name("shader pack build".to_owned())
            // The translators recurse over a pack's source; give them the
            // main thread's room, not a spawned thread's 2 MiB.
            .stack_size(WORKER_STACK)
            .spawn(move || {
                // The receiver outlives the worker (see `Packs::retired`),
                // so what it built is always freed.
                let _ = sender.send(work(&flag));
            })
            .map_err(|e| format!("cannot start the shader pack worker: {e}"))?;
        Ok(Self {
            receiver,
            worker,
            cancel,
            started: Instant::now(),
            frames: 0,
            dimension,
            targets,
        })
    }

    /// The worker's result, once it is done.
    fn poll(&self) -> Option<Finished> {
        match self.receiver.try_recv() {
            Ok(finished) => Some(finished),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Finished {
                built: Err("the shader pack worker stopped".to_owned()),
                stats: BuildStats::default(),
            }),
        }
    }
}

/// Where the selected pack's build is.
#[derive(Default)]
enum State {
    /// Nothing asked for: an Iris pack waits for a world frame's dimension.
    #[default]
    Idle,
    Building(Job),
    /// An Iris build, done and waiting for its block ids.
    Ready {
        built: Box<Built>,
        dimension: Option<String>,
        waited: (Instant, u32, BuildStats),
    },
    /// Built and installed; it builds again if the active pack goes.
    Done,
    /// Not built again until selected anew, or, for an Iris pack, in another
    /// dimension.
    Failed {
        dimension: Option<String>,
    },
}

impl State {
    /// Whether an Iris pack in this state needs a build for `dimension`,
    /// when it doesn't draw there: not if one is building or built for it,
    /// or failed there.
    fn wants(&self, dimension: &str) -> bool {
        let for_it = |d: &Option<String>| d.as_deref() == Some(dimension);
        match self {
            Self::Building(job) => !for_it(&job.dimension),
            Self::Ready { dimension: d, .. } | Self::Failed { dimension: d } => !for_it(d),
            Self::Idle | Self::Done => true,
        }
    }
}

struct Selected {
    path: PathBuf,
    name: String,
    native: bool,
    state: State,
}

/// The selected pack, its build, and the pack drawing.
pub(super) struct Packs {
    selected: Option<Selected>,
    /// Drawing; it may be an earlier selection's while the selected pack
    /// builds.
    active: Option<Drawing>,
    /// Builds superseded before their workers ended.
    retired: Vec<Job>,
    /// Where pipeline caches are kept; none keeps none.
    cache_dir: Option<PathBuf>,
}

/// What an Iris build needs from the renderer.
pub(super) struct IrisInputs {
    pub swapchain_targets: backend::PipelineTargets,
    /// The chunk store's record layout, which the renderer keeps until it
    /// has joined every worker.
    pub records_layout: backend::BindGroupLayout,
}

/// What activating an Iris build needs from the renderer.
pub(super) struct IrisResources<'a> {
    pub swapchain_targets: backend::PipelineTargets,
    pub atlas: &'a super::chunk::atlas::TextureAtlas,
    pub lightmap: &'a super::pipelines::lightmap::Lightmap,
    pub block_ids: Option<&'a Arc<PackBlockIds>>,
}

impl Packs {
    pub fn new(cache_dir: Option<PathBuf>) -> Self {
        Self {
            selected: None,
            active: None,
            retired: Vec::new(),
            cache_dir,
        }
    }

    pub fn selected_path(&self) -> Option<&Path> {
        self.selected.as_ref().map(|s| s.path.as_path())
    }

    pub fn active(&self) -> Option<&Active> {
        self.active.as_ref().map(|drawing| &drawing.pack)
    }

    fn active_mut(&mut self) -> Option<&mut Active> {
        self.active.as_mut().map(|drawing| &mut drawing.pack)
    }

    /// Takes the pack drawing for a frame that borrows the renderer, to
    /// give back with [`Self::restore`].
    pub fn take_drawing(&mut self) -> Option<Drawing> {
        self.active.take()
    }

    pub fn restore(&mut self, drawing: Drawing) {
        debug_assert!(self.active.is_none(), "no pack installs during a frame");
        self.active = Some(drawing);
    }

    /// Selects the pack at `path`, or none. The pack drawing keeps drawing
    /// until the new one is built; turning packs off stops it now. A native
    /// pack starts building at once, an Iris pack at its first world frame,
    /// which names the dimension.
    pub fn select(
        &mut self,
        path: Option<&Path>,
        device: &Arc<backend::Device>,
        swapchain: backend::Format,
    ) {
        if self.selected_path() == path {
            return;
        }
        if let Some(old) = self.selected.take() {
            self.drop_build(device, old.state);
        }
        let Some(path) = path else {
            self.deactivate(device);
            return;
        };
        let native = super::native::is_native(path);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        tracing::info!("Selected shader pack {name}");
        let mut selected = Selected {
            path: path.to_path_buf(),
            name,
            native,
            state: State::Idle,
        };
        let drawn = self.active.as_ref().is_some_and(|d| d.path == path);
        if native && drawn {
            // Selected again while it still draws, as after another pack
            // was selected and dropped before it was built.
            selected.state = State::Done;
        } else if native {
            selected.state = self.spawn_native(device, path, swapchain);
        }
        self.selected = Some(selected);
    }

    fn spawn_native(
        &self,
        device: &Arc<backend::Device>,
        path: &Path,
        swapchain: backend::Format,
    ) -> State {
        let device = Arc::clone(device);
        let worker_path = path.to_path_buf();
        let cache_dir = self.cache_dir.clone();
        let job = Job::spawn(None, None, move |cancel| {
            let path = worker_path;
            let started = Instant::now();
            let (built, mut stats) = match NativePack::load(&path) {
                Ok(mut pack) => {
                    let file = cache_file(cache_dir.as_deref(), &path, None, &device, cancel);
                    with_cache(&device, file, |cache| {
                        match pack.make_pipelines(&device, cache, swapchain, cancel) {
                            Ok(()) => Ok(pack),
                            Err(e) => {
                                pack.destroy(&device);
                                Err(e)
                            }
                        }
                    })
                }
                Err(e) => (Err(e), BuildStats::default()),
            };
            stats.build = started.elapsed();
            Finished {
                built: built.map(|pack| Built::Native(Box::new(pack))),
                stats,
            }
        });
        match job {
            Ok(job) => State::Building(job),
            Err(error) => {
                tracing::error!("Shader pack {}: {error}", path.display());
                State::Failed { dimension: None }
            }
        }
    }

    /// Starts building the selected Iris pack for `dimension` and the
    /// swapchain `inputs` names, unless it draws there or a build for both
    /// runs or waits. A build for another dimension or swapchain is dropped,
    /// and so is any build once the pack draws for this dimension again.
    pub fn request_iris(
        &mut self,
        device: &Arc<backend::Device>,
        dimension: &str,
        inputs: IrisInputs,
    ) {
        let Some(selected) = &mut self.selected else {
            return;
        };
        if selected.native {
            return;
        }
        let drawn = self.active.as_ref().is_some_and(|drawing| {
            drawing.path == selected.path && drawing.dimension.as_deref() == Some(dimension)
        });
        if drawn {
            let state = std::mem::replace(&mut selected.state, State::Done);
            self.drop_build(device, state);
            return;
        }
        let IrisInputs {
            swapchain_targets,
            records_layout,
        } = inputs;
        let stale = match &selected.state {
            State::Building(job) => job.targets != Some(swapchain_targets),
            State::Ready { built, .. } => match &**built {
                Built::Iris { programs, .. } => programs.swapchain_targets() != swapchain_targets,
                Built::Native(_) => false,
            },
            _ => false,
        };
        if !stale && !selected.state.wants(dimension) {
            return;
        }
        let selected = self.selected.take().expect("checked above");
        self.drop_build(device, selected.state);
        let path = selected.path.clone();
        let cache_dir = self.cache_dir.clone();
        let worker_device = Arc::clone(device);
        let worker_dimension = dimension.to_owned();
        let job = Job::spawn(
            Some(dimension.to_owned()),
            Some(swapchain_targets),
            move |cancel| {
                let device = worker_device;
                let dimension = worker_dimension;
                let started = Instant::now();
                let lowered =
                    ShaderPack::open(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|files| {
                            let lowered = lower_iris(&files, &dimension, &device, cancel)?;
                            let graphs = PackGraphs::iris(lowered.graph.clone())?;
                            graphs.check_textures(&device)?;
                            Ok((files, lowered, graphs))
                        });
                let (built, mut stats) = match lowered {
                    Ok((files, lowered, graphs)) => {
                        let file = cache_file(
                            cache_dir.as_deref(),
                            &path,
                            Some(&dimension),
                            &device,
                            cancel,
                        );
                        let (programs, stats) = with_cache(&device, file, |cache| {
                            PackPrograms::build(
                                &device,
                                cache,
                                &files,
                                &lowered,
                                swapchain_targets,
                                records_layout,
                                cancel,
                            )
                        });
                        (
                            programs.map(|programs| Built::Iris {
                                files: Box::new(files),
                                graphs: Box::new(graphs),
                                programs: Box::new(programs),
                            }),
                            stats,
                        )
                    }
                    Err(e) => (Err(e), BuildStats::default()),
                };
                stats.build = started.elapsed();
                Finished { built, stats }
            },
        );
        let state = match job {
            Ok(job) => State::Building(job),
            Err(error) => {
                tracing::error!("Shader pack {}: {error}", selected.name);
                State::Failed {
                    dimension: Some(dimension.to_owned()),
                }
            }
        };
        self.selected = Some(Selected { state, ..selected });
    }

    /// Takes a finished build and installs it if it can draw: a native pack
    /// at once, an Iris pack once its block ids are built. A failed build
    /// logs its findings and turns the pack drawing off. Frees what
    /// superseded workers left. Call at the start of a world frame.
    pub fn update(&mut self, device: &backend::Device, iris: IrisResources<'_>) {
        self.reap(device);
        let Some(selected) = &mut self.selected else {
            return;
        };
        if let State::Building(job) = &mut selected.state {
            let finished = job.poll();
            if finished.is_none() && job.started.elapsed() > BUILD_TIMEOUT {
                tracing::error!(
                    "Shader pack {} failed: it didn't build in {} s",
                    selected.name,
                    BUILD_TIMEOUT.as_secs()
                );
                let dimension = job.dimension.clone();
                let State::Building(job) =
                    std::mem::replace(&mut selected.state, State::Failed { dimension })
                else {
                    unreachable!("matched above");
                };
                job.cancel.store(true, Ordering::Relaxed);
                self.retired.push(job);
                self.deactivate(device);
                return;
            }
            let Some(finished) = finished else {
                job.frames += 1;
                return;
            };
            let State::Building(job) = std::mem::take(&mut selected.state) else {
                unreachable!("matched above");
            };
            // It has sent its one result.
            let _ = job.worker.join();
            match finished.built {
                Ok(built) => {
                    selected.state = State::Ready {
                        built: Box::new(built),
                        dimension: job.dimension,
                        waited: (job.started, job.frames, finished.stats),
                    };
                }
                Err(error) => {
                    tracing::error!("Shader pack {} failed: {error}", selected.name);
                    selected.state = State::Failed {
                        dimension: job.dimension,
                    };
                    self.deactivate(device);
                    return;
                }
            }
        }
        let State::Ready { built, .. } = &selected.state else {
            return;
        };
        if matches!(&**built, Built::Iris { programs, .. }
            if programs.swapchain_targets() != iris.swapchain_targets)
        {
            // Built for a swapchain since replaced: build again.
            let state = std::mem::take(&mut selected.state);
            self.drop_build(device, state);
            return;
        }
        let State::Ready { built, .. } = &selected.state else {
            return;
        };
        let block_ids = match &**built {
            Built::Iris { files, .. } => {
                let Some(ids) = iris
                    .block_ids
                    .filter(|ids| Arc::ptr_eq(&ids.source, &files.block_ids))
                else {
                    return;
                };
                Some(Arc::clone(ids))
            }
            Built::Native(_) => None,
        };
        let State::Ready {
            built,
            dimension,
            waited: (started, frames, stats),
        } = std::mem::replace(&mut selected.state, State::Done)
        else {
            unreachable!("matched above");
        };
        let label = match &*built {
            Built::Iris { files, .. } => files.name.clone(),
            Built::Native(pack) => format!("{} ({})", selected.name, pack.name),
        };
        let active = match (*built, block_ids) {
            (
                Built::Iris {
                    files,
                    graphs,
                    programs,
                },
                Some(block_ids),
            ) => Active::Iris(Box::new(IrisActive {
                renderer: PackRenderer::new(
                    device,
                    *programs,
                    iris.atlas,
                    iris.lightmap,
                    &block_ids,
                ),
                graphs: *graphs,
                files: *files,
                block_ids,
            })),
            (Built::Native(mut pack), _) => {
                pack.restart_clock();
                Active::Native(pack)
            }
            (Built::Iris { .. }, None) => unreachable!("an Iris build waits for its ids"),
        };
        tracing::info!(
            "Shader pack {label} active {} ms after it was selected or needed, {frames} frames \
             drawn meanwhile; built in {} ms, {} ms of it making pipelines from {} KB of \
             pipeline cache, {} KB saved",
            started.elapsed().as_millis(),
            stats.build.as_millis(),
            stats.pipelines.as_millis(),
            stats.cache_loaded / 1024,
            stats.cache_saved / 1024,
        );
        let path = selected.path.clone();
        self.deactivate(device);
        self.active = Some(Drawing {
            pack: active,
            path,
            dimension,
        });
    }

    /// Where the selected pack is: `off` (none selected), `building`,
    /// `drawing`, or `failed` (the frame draws vanilla).
    #[cfg(feature = "test-harness")]
    pub fn state(&self) -> &'static str {
        let Some(selected) = &self.selected else {
            return "off";
        };
        match &selected.state {
            State::Failed { .. } => "failed",
            State::Done if self.active.is_some() => "drawing",
            State::Idle | State::Building(_) | State::Ready { .. } | State::Done => "building",
        }
    }

    /// The Iris pack whose block ids the world should build: one ready to
    /// draw, or the one drawing.
    pub fn iris_files(&self) -> Option<&ShaderPack> {
        if let Some(Selected {
            state: State::Ready { built, .. },
            ..
        }) = &self.selected
            && let Built::Iris { files, .. } = &**built
        {
            return Some(files);
        }
        match self.active() {
            Some(Active::Iris(iris)) => Some(&iris.files),
            _ => None,
        }
    }

    /// Stops the pack drawing; the selected pack builds again at its next
    /// world frame, as when the atlas it binds is replaced.
    pub fn invalidate(&mut self, device: &backend::Device) {
        self.deactivate(device);
    }

    /// The swapchain's format changed: an Iris pack's final pass draws into
    /// it, so the one drawing stops and one building is dropped, to be built
    /// again. A native pack makes such pipelines again as it draws.
    pub fn swapchain_changed(&mut self, device: &backend::Device) {
        if let Some(Active::Iris(_)) = self.active() {
            self.deactivate(device);
        }
        if let Some(selected) = &mut self.selected
            && !selected.native
        {
            let state = std::mem::take(&mut selected.state);
            self.drop_build(device, state);
        }
    }

    /// The swapchain was made again, its depth with it, and `resized`: the
    /// pack drawing drops what names the old views, and its textures of the
    /// old size. One still building has made neither. The GPU is idle.
    pub fn swapchain_recreated(&mut self, device: &backend::Device, resized: bool) {
        match self.active_mut() {
            Some(Active::Iris(iris)) => iris.graphs.swapchain_recreated(device, resized),
            Some(Active::Native(native)) => native.graphs().swapchain_recreated(device, resized),
            None => {}
        }
    }

    /// Stops the pack drawing after its frame failed to record; it builds
    /// again only once selected anew.
    pub fn fail_active(&mut self, device: &backend::Device, error: &str) {
        let Some(Drawing {
            pack,
            path,
            dimension,
        }) = self.active.take()
        else {
            return;
        };
        device.wait_idle();
        pack.destroy(device);
        let name = path.file_name().unwrap_or(path.as_os_str());
        tracing::error!("Shader pack {} failed: {error}", name.display());
        if let Some(selected) = &mut self.selected
            && selected.path == path
            && matches!(selected.state, State::Done)
        {
            selected.state = State::Failed { dimension };
        }
    }

    /// Frees the pack drawing, which the GPU must be done with.
    fn deactivate(&mut self, device: &backend::Device) {
        if let Some(drawing) = self.active.take() {
            device.wait_idle();
            drawing.pack.destroy(device);
        }
    }

    /// Lets go of a build nothing wants: a done one is freed now, as no
    /// frame drew with it, a running one once its worker ends.
    fn drop_build(&mut self, device: &backend::Device, state: State) {
        match state {
            State::Building(job) => {
                job.cancel.store(true, Ordering::Relaxed);
                self.retired.push(job);
            }
            State::Ready { built, .. } => built.destroy(device),
            State::Idle | State::Done | State::Failed { .. } => {}
        }
    }

    /// Frees what superseded workers built once they end.
    fn reap(&mut self, device: &backend::Device) {
        let (ended, running) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition(|job| job.worker.is_finished());
        self.retired = running;
        for job in ended {
            let _ = job.worker.join();
            if let Ok(Finished {
                built: Ok(built), ..
            }) = job.receiver.try_recv()
            {
                built.destroy(device);
            }
        }
    }

    /// Stops every worker and frees everything, before the device goes.
    /// Returns whether every worker stopped: if one didn't, it may still use
    /// the device and what it was given, so the caller must free neither.
    pub fn shut_down(&mut self, device: &backend::Device) -> bool {
        if let Some(selected) = self.selected.take() {
            self.drop_build(device, selected.state);
        }
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        while !self.retired.is_empty() && Instant::now() < deadline {
            self.reap(device);
            std::thread::sleep(Duration::from_millis(5));
        }
        self.reap(device);
        self.deactivate(device);
        self.retired.is_empty()
    }
}

/// `pack`'s frame in `dimension` for `device`, its warnings logged at debug
/// level; every finding, rendered with the pack's lines, if it fails.
fn lower_iris(
    pack: &ShaderPack,
    dimension: &str,
    device: &backend::Device,
    cancel: &AtomicBool,
) -> Result<Lowered, String> {
    let limits = Limits {
        texture_size: &|format| device.max_texture_size_for(texture_format(format)),
        // Set 3 has one more, a geometry program's albedo.
        samplers: device.max_samplers.saturating_sub(1),
    };
    let lowered = lower::lower_for(pack, dimension, limits, cancel);
    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED.to_owned());
    }
    let lowered = lowered.map_err(|findings| lower::render(&findings, pack))?;
    if !lowered.warnings.is_empty() {
        tracing::debug!(
            "Shader pack {} in {dimension}: {} warnings\n{}",
            pack.name,
            lowered.warnings.len(),
            lower::render(&lowered.warnings, pack)
        );
    }
    Ok(lowered)
}

/// The pack's cache file in `dir`, if there is a dir and the pack can be
/// read for its key.
fn cache_file(
    dir: Option<&Path>,
    pack: &Path,
    dimension: Option<&str>,
    device: &backend::Device,
    cancel: &AtomicBool,
) -> Option<CacheFile> {
    CacheFile::new(dir?, pack, dimension, &device.identity, cancel)
        .inspect_err(|e| tracing::warn!("No pipeline cache for {}: {e}", pack.display()))
        .ok()
}

/// The size of `VkPipelineCacheHeaderVersionOne`, all an empty cache holds.
const VULKAN_HEADER: usize = 32;

/// Runs `build` with a pipeline cache started from `file`, then saves the
/// cache to `file` if the build succeeded and added to it, or the driver
/// refused what the file held.
fn with_cache<T>(
    device: &backend::Device,
    file: Option<CacheFile>,
    build: impl FnOnce(Option<&backend::PipelineCache>) -> Result<T, String>,
) -> (Result<T, String>, BuildStats) {
    let mut stats = BuildStats::default();
    let loaded = file.as_ref().map(CacheFile::load).unwrap_or_default();
    stats.cache_loaded = loaded.len();
    let cache = file.as_ref().and_then(|_| {
        backend::PipelineCache::new(device, &loaded)
            .inspect_err(|e| tracing::warn!("{e}"))
            .ok()
    });
    let started = Instant::now();
    let built = build(cache.as_ref().map(|(cache, _)| cache));
    stats.pipelines = started.elapsed();
    if let (Some((cache, used)), Some(file)) = (cache, file) {
        // A failed or cancelled build's pipelines aren't worth keeping.
        let data = built.as_ref().ok().map(|_| cache.data(device));
        match data {
            Some(Ok(data)) if needs_saving(data.len(), loaded.len(), used) => {
                stats.cache_saved = data.len();
                if let Err(e) = file.save(&data) {
                    tracing::warn!("Cannot save {}: {e}", file.path().display());
                }
            }
            Some(Ok(_)) | None => {}
            Some(Err(e)) => tracing::warn!("{e}"),
        }
        cache.destroy(device);
    }
    (built, stats)
}

/// Whether a cache of `size` bytes, started from `loaded` bytes the driver
/// `used` or refused, holds pipelines the file doesn't.
fn needs_saving(size: usize, loaded: usize, used: bool) -> bool {
    size > VULKAN_HEADER && (!used || size > loaded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(dimension: &str) -> Job {
        Job::spawn(Some(dimension.to_owned()), None, |_| Finished {
            built: Err("no GPU here".to_owned()),
            stats: BuildStats::default(),
        })
        .expect("a worker starts")
    }

    #[test]
    fn an_iris_pack_builds_once_per_dimension_it_needs() {
        let (overworld, nether) = ("minecraft:overworld", "minecraft:the_nether");
        assert!(State::Idle.wants(overworld));
        // Built, but what drew it went (a new atlas, other block ids).
        assert!(State::Done.wants(overworld));
        let building = State::Building(job(overworld));
        assert!(!building.wants(overworld));
        assert!(building.wants(nether), "a dimension change supersedes it");
        let failed = State::Failed {
            dimension: Some(overworld.to_owned()),
        };
        assert!(
            !failed.wants(overworld),
            "a failure isn't retried every frame"
        );
        assert!(failed.wants(nether));
    }

    #[test]
    fn a_cache_is_saved_when_it_grew_or_the_driver_refused_the_file() {
        assert!(needs_saving(4096, 0, false), "a first build");
        assert!(!needs_saving(VULKAN_HEADER, 0, false), "nothing compiled");
        assert!(!needs_saving(4096, 4096, true), "all from the file");
        assert!(needs_saving(5000, 4096, true), "more pipelines");
        assert!(needs_saving(4000, 4096, false), "the driver refused it");
    }

    #[test]
    fn a_worker_that_stops_reports_a_failure() {
        let job = job("minecraft:overworld");
        let finished = loop {
            if let Some(finished) = job.poll() {
                break finished;
            }
            std::thread::yield_now();
        };
        assert_eq!(finished.built.err().as_deref(), Some("no GPU here"));
        // One that ends without sending, as a panicking one does.
        let (sender, receiver) = mpsc::channel::<Finished>();
        drop(sender);
        let dead = Job {
            receiver,
            worker: std::thread::spawn(|| {}),
            ..job
        };
        assert!(dead.poll().is_some_and(|f| f.built.is_err()));
    }
}
