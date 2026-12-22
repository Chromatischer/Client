//! What each pass of the frame costs, for the debug screen: the GPU's time
//! from its timestamps and the CPU's time recording it, averaged over half
//! a second so the numbers can be read.

use std::borrow::Cow;
use std::time::{Duration, Instant};

/// How long the debug screen's numbers are averaged over.
const WINDOW: Duration = Duration::from_millis(500);

/// A pass's name, `pack/<name>` for a pack's own.
pub type PassName = Cow<'static, str>;

/// One pass's mean over the frames of a window that ran it, in
/// milliseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct PassTime {
    pub name: PassName,
    /// None on a device without timestamps.
    pub gpu: Option<f32>,
    pub cpu: Option<f32>,
}

impl PassTime {
    fn total(&self) -> f32 {
        self.gpu.unwrap_or(0.0) + self.cpu.unwrap_or(0.0)
    }
}

/// Which clock a time is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Gpu,
    Cpu,
}

/// A sum of times and how many were added.
#[derive(Clone, Copy, Debug, Default)]
struct Sum(f32, u32);

impl Sum {
    fn mean(self) -> Option<f32> {
        (self.1 > 0).then_some(self.0 / self.1 as f32)
    }
}

/// Sums each pass's times by name, in the order passes were first seen.
#[derive(Debug, Default)]
pub struct Totals(Vec<(PassName, [Sum; 2])>);

impl Totals {
    /// Adds one frame's times.
    pub fn add(&mut self, side: Side, times: &[(PassName, f32)]) {
        // Where the frame is in the list: a pass seen first this frame goes
        // after the one it follows.
        let mut next = 0;
        for (name, ms) in times {
            let at = match self.0.iter().position(|(n, _)| n == name) {
                Some(at) => at,
                None => {
                    self.0.insert(next, (name.clone(), Default::default()));
                    next
                }
            };
            next = at + 1;
            let sum = &mut self.0[at].1[side as usize];
            sum.0 += ms;
            sum.1 += 1;
        }
    }

    pub fn means(&self) -> Vec<PassTime> {
        self.0
            .iter()
            .map(|(name, [gpu, cpu])| PassTime {
                name: name.clone(),
                gpu: gpu.mean(),
                cpu: cpu.mean(),
            })
            .collect()
    }
}

/// The debug screen's numbers.
#[derive(Debug, Default)]
pub struct PassTimes {
    totals: Totals,
    since: Option<Instant>,
    shown: Vec<PassTime>,
}

impl PassTimes {
    /// Adds a frame drawn at `now`: its CPU times, and the GPU's of the
    /// last frame it finished.
    pub fn add(&mut self, now: Instant, gpu: &[(PassName, f32)], cpu: &[(PassName, f32)]) {
        self.totals.add(Side::Gpu, gpu);
        self.totals.add(Side::Cpu, cpu);
        let since = *self.since.get_or_insert(now);
        // The first numbers show at once.
        if self.shown.is_empty() || now.duration_since(since) >= WINDOW {
            self.shown = self.totals.means();
            self.totals = Totals::default();
            self.since = Some(now);
        }
    }

    /// Forgets everything: nothing asks for the numbers now.
    pub fn clear(&mut self) {
        if self.since.is_some() {
            *self = Self::default();
        }
    }

    pub fn shown(&self) -> &[PassTime] {
        &self.shown
    }
}

/// `rows` as the debug screen lists them: a total, then at most `most`
/// passes in frame order, leaving out the cheapest, which one line sums up.
pub fn lines(rows: &[PassTime], most: usize) -> Vec<String> {
    let times = |gpu: Option<f32>, cpu: Option<f32>| {
        let ms = |v: Option<f32>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
        format!("{} / {} ms", ms(gpu), ms(cpu))
    };
    let sum = |rows: &[&PassTime]| {
        let side = |f: fn(&PassTime) -> Option<f32>| {
            rows.iter()
                .filter_map(|r| f(r))
                .fold(None, |sum: Option<f32>, v| Some(sum.unwrap_or(0.0) + v))
        };
        times(side(|r| r.gpu), side(|r| r.cpu))
    };
    if rows.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|a, b| rows[*b].total().total_cmp(&rows[*a].total()));
    let (listed, rest) = order.split_at(most.min(rows.len()));
    let mut listed = listed.to_vec();
    listed.sort_unstable();
    let mut lines = vec![format!(
        "Passes, GPU / CPU: {}",
        sum(&rows.iter().collect::<Vec<_>>())
    )];
    for row in listed.into_iter().map(|i| &rows[i]) {
        lines.push(format!("  {}: {}", row.name, times(row.gpu, row.cpu)));
    }
    if !rest.is_empty() {
        let rest: Vec<&PassTime> = rest.iter().map(|i| &rows[*i]).collect();
        lines.push(format!("  {} more: {}", rest.len(), sum(&rest)));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times(times: &[(&'static str, f32)]) -> Vec<(PassName, f32)> {
        times
            .iter()
            .map(|(n, ms)| (Cow::Borrowed(*n), *ms))
            .collect()
    }

    fn row(name: &'static str, gpu: f32, cpu: f32) -> PassTime {
        PassTime {
            name: Cow::Borrowed(name),
            gpu: Some(gpu),
            cpu: Some(cpu),
        }
    }

    #[test]
    fn a_pass_averages_over_the_frames_that_ran_it_in_frame_order() {
        let mut totals = Totals::default();
        totals.add(Side::Gpu, &times(&[("sky", 1.0), ("hud", 1.0)]));
        totals.add(
            Side::Gpu,
            &times(&[("sky", 3.0), ("distant", 5.0), ("hud", 2.0)]),
        );
        totals.add(Side::Cpu, &times(&[("sky", 0.5)]));
        let cpu = |mut row: PassTime, cpu| {
            row.cpu = cpu;
            row
        };
        assert_eq!(
            totals.means(),
            [
                row("sky", 2.0, 0.5),
                cpu(row("distant", 5.0, 0.0), None),
                cpu(row("hud", 1.5, 0.0), None),
            ]
        );
    }

    #[test]
    fn the_numbers_change_once_a_window() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut shown = PassTimes::default();
        let gpu = |ms| times(&[("sky", ms)]);
        shown.add(at(0), &gpu(1.0), &[]);
        assert_eq!(shown.shown()[0].gpu, Some(1.0), "the first show at once");
        shown.add(at(100), &gpu(2.0), &[]);
        shown.add(at(200), &gpu(4.0), &[]);
        assert_eq!(shown.shown()[0].gpu, Some(1.0));
        shown.add(at(500), &gpu(6.0), &[]);
        assert_eq!(shown.shown()[0].gpu, Some(4.0));
        shown.clear();
        assert!(shown.shown().is_empty());
    }

    #[test]
    fn a_long_list_sums_up_its_cheapest_passes() {
        let rows = [
            row("sky", 0.25, 0.25),
            row("pack/a", 2.0, 0.0),
            row("pack/b", 0.5, 0.25),
            row("hud", 1.0, 0.5),
        ];
        assert_eq!(
            lines(&rows, 2),
            [
                "Passes, GPU / CPU: 3.75 / 1.00 ms",
                "  pack/a: 2.00 / 0.00 ms",
                "  hud: 1.00 / 0.50 ms",
                "  2 more: 0.75 / 0.50 ms",
            ]
        );
        assert_eq!(lines(&rows, 9).len(), 5);
        assert!(lines(&[], 9).is_empty());
        let untimed = PassTime {
            gpu: None,
            ..row("sky", 0.0, 0.5)
        };
        assert_eq!(
            lines(&[untimed], 9),
            ["Passes, GPU / CPU: - / 0.50 ms", "  sky: - / 0.50 ms"]
        );
    }
}
