//! The clock a native pack's shaders read as `frame.seconds`, `frame.delta`
//! and `frame.index`. Frozen, every frame reads the same moment, so frames
//! of different builds or runs can be compared.

use std::time::Instant;

/// `frame.seconds` starts over after this long, while an `f32` still holds
/// it to the millisecond.
const WRAP: f64 = 3600.0;

/// What one frame reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    /// Seconds since the pack started drawing.
    pub seconds: f32,
    /// Seconds since the last frame.
    pub delta: f32,
    /// Frames since the pack started drawing.
    pub index: u32,
}

#[derive(Debug)]
pub struct Clock {
    seconds: f64,
    index: u32,
    last: Instant,
    frozen: bool,
}

impl Clock {
    pub fn new(now: Instant) -> Self {
        Self {
            seconds: 0.0,
            index: 0,
            last: now,
            frozen: false,
        }
    }

    /// Starts over for another pack; a frozen clock keeps its moment.
    pub fn restart(&mut self, now: Instant) {
        if !self.frozen {
            *self = Self::new(now);
        }
    }

    /// The moment the frame drawn at `now` reads.
    pub fn frame(&mut self, now: Instant) -> Moment {
        let delta = if self.frozen {
            0.0
        } else {
            now.saturating_duration_since(self.last).as_secs_f64()
        };
        self.last = now;
        self.seconds += delta;
        let moment = Moment {
            seconds: (self.seconds % WRAP) as f32,
            delta: delta as f32,
            index: self.index,
        };
        if !self.frozen {
            self.index = self.index.wrapping_add(1);
        }
        moment
    }

    pub fn frozen(&self) -> bool {
        self.frozen
    }

    /// Stops the clock where it is, or lets it run on from there.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Stops the clock at `seconds`, as if every frame before had taken a
    /// 60th.
    #[cfg(any(test, feature = "test-harness"))]
    pub fn freeze_at(&mut self, seconds: f32) {
        self.seconds = f64::from(seconds.max(0.0));
        self.index = (self.seconds * 60.0) as u32;
        self.frozen = true;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_frozen_clock_reads_one_moment_and_runs_on_from_it() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut clock = Clock::new(start);
        assert_eq!(clock.frame(at(0)).index, 0);
        let moment = clock.frame(at(500));
        assert_eq!((moment.seconds, moment.delta, moment.index), (0.5, 0.5, 1));
        clock.set_frozen(true);
        let held = clock.frame(at(900));
        assert_eq!((held.seconds, held.delta, held.index), (0.5, 0.0, 2));
        assert_eq!(clock.frame(at(5000)), held);
        clock.restart(at(5000));
        assert_eq!(clock.frame(at(5500)), held, "another pack reads it too");
        clock.set_frozen(false);
        let moment = clock.frame(at(5750));
        assert_eq!(
            (moment.seconds, moment.delta, moment.index),
            (0.75, 0.25, 2)
        );
        clock.restart(at(6000));
        assert_eq!(clock.frame(at(6000)).seconds, 0.0);
    }

    #[test]
    fn a_clock_frozen_at_a_time_reads_the_same_in_every_run() {
        let start = Instant::now();
        let mut clock = Clock::new(start);
        clock.frame(start + Duration::from_secs(7));
        clock.freeze_at(2.5);
        let moment = clock.frame(start + Duration::from_secs(9));
        assert_eq!(
            (moment.seconds, moment.delta, moment.index),
            (2.5, 0.0, 150)
        );
    }

    #[test]
    fn seconds_start_over_within_the_hour() {
        let start = Instant::now();
        let mut clock = Clock::new(start);
        let moment = clock.frame(start + Duration::from_secs(3601));
        assert_eq!(moment.seconds, 1.0);
        assert_eq!(moment.delta, 3601.0);
    }
}
