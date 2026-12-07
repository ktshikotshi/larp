//! Who waits for the host's submission lock (`Host::submitted`), and behind
//! whom: the measurement a lock per host queue would be judged by.
//!
//! The lock is taken by [`crate::host::Host`]'s submissions, for the
//! graphics or the compute host queue (`crate::queues`), and by settles of
//! the flights in the air outside a submission (`settle_now`). A lock per
//! queue could only let a graphics submission prepare while a compute one
//! holds the lock (or the reverse): the waits of one queue's submissions
//! behind the other queue's are the most such a split could give back. The
//! waits behind the same queue, and behind a settle, it would not.
//!
//! Every take of the lock goes through [`take`]: a `try_lock` first, so an
//! uncontended take costs one atomic more. A take that finds the lock held
//! reads which kind of taker holds it ([`HOLDER`], set by every take), waits
//! and counts the wait by (waiter, holder). Every [`REPORT_EVERY_US`] a line
//! in the log says what was counted since the last one, when anything was
//! waited for; `LARP_SUBMIT_LOCK_REPORT=0` turns the line off (the counting
//! stays, it is that cheap).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Takers of the lock: the two host queues' submissions, by
/// `crate::queues::GRAPHICS` and `COMPUTE`, and a settle outside one.
pub(crate) const SETTLE: usize = 2;
const KINDS: usize = 3;
const NAMES: [&str; KINDS] = ["graphics", "compute", "settle"];

/// The kind of the last taker, plus one (0: none yet). Read by a waiter
/// while the lock is held, so it names the holder then.
static HOLDER: AtomicUsize = AtomicUsize::new(0);

/// Per (waiter, holder kind): takes that waited, and microseconds waited.
static WAITS: [[AtomicU64; KINDS]; KINDS] = [const { [const { AtomicU64::new(0) }; KINDS] }; KINDS];
static WAITED_US: [[AtomicU64; KINDS]; KINDS] =
    [const { [const { AtomicU64::new(0) }; KINDS] }; KINDS];
/// Per waiter kind: every take, waited or not; and the longest wait (us).
static TAKES: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static LONGEST_US: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// The last report ([`crate::host::now_us`]).
static REPORTED: AtomicU64 = AtomicU64::new(0);
const REPORT_EVERY_US: u64 = 10_000_000;

fn report_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SUBMIT_LOCK_REPORT")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"))
    })
}

/// Takes `lock` for a taker of kind `who` (a host queue or [`SETTLE`]),
/// counting a wait for it by who held it.
pub(crate) fn take<T>(lock: &Mutex<T>, who: usize) -> MutexGuard<'_, T> {
    let who = who.min(KINDS - 1);
    TAKES[who].fetch_add(1, Ordering::Relaxed);
    let guard = match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let holder = HOLDER
                .load(Ordering::Relaxed)
                .checked_sub(1)
                .unwrap_or(SETTLE)
                .min(KINDS - 1);
            let began = std::time::Instant::now();
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let us = began.elapsed().as_micros() as u64;
            WAITS[who][holder].fetch_add(1, Ordering::Relaxed);
            WAITED_US[who][holder].fetch_add(us, Ordering::Relaxed);
            LONGEST_US[who].fetch_max(us, Ordering::Relaxed);
            guard
        }
    };
    HOLDER.store(who + 1, Ordering::Relaxed);
    maybe_report(crate::host::now_us());
    guard
}

/// Logs and clears what was counted, at most every [`REPORT_EVERY_US`].
fn maybe_report(now: u64) {
    let last = REPORTED.load(Ordering::Relaxed);
    if last == 0 {
        let _ = REPORTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
        return;
    }
    if now < last + REPORT_EVERY_US
        || REPORTED
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let seconds = (now - last) as f64 / 1e6;
    let mut takes = [0u64; KINDS];
    let mut waits = [[0u64; KINDS]; KINDS];
    let mut waited = [[0u64; KINDS]; KINDS];
    let mut longest = [0u64; KINDS];
    for w in 0..KINDS {
        takes[w] = TAKES[w].swap(0, Ordering::Relaxed);
        longest[w] = LONGEST_US[w].swap(0, Ordering::Relaxed);
        for h in 0..KINDS {
            waits[w][h] = WAITS[w][h].swap(0, Ordering::Relaxed);
            waited[w][h] = WAITED_US[w][h].swap(0, Ordering::Relaxed);
        }
    }
    if !report_on() || waits.iter().flatten().all(|&n| n == 0) {
        return;
    }
    let ms = |us: u64| us as f64 / 1000.0;
    let mut parts = Vec::with_capacity(KINDS);
    for w in 0..KINDS {
        if takes[w] == 0 {
            continue;
        }
        let total: u64 = waited[w].iter().sum();
        let behind: Vec<String> = (0..KINDS)
            .filter(|&h| waits[w][h] > 0)
            .map(|h| {
                format!(
                    "behind {} {}x {:.1} ms",
                    NAMES[h],
                    waits[w][h],
                    ms(waited[w][h])
                )
            })
            .collect();
        parts.push(format!(
            "{}: {} takes, waited {:.1} ms/s (longest {:.1} ms){}{}",
            NAMES[w],
            takes[w],
            ms(total) / seconds,
            ms(longest[w]),
            if behind.is_empty() { "" } else { ": " },
            behind.join(", "),
        ));
    }
    // The waits a lock per host queue could give back: one queue's
    // submissions behind the other queue's.
    let cross = waited[crate::queues::GRAPHICS][crate::queues::COMPUTE]
        + waited[crate::queues::COMPUTE][crate::queues::GRAPHICS];
    tracing::info!(
        "submission lock over {seconds:.1} s: {}; waits across host queues (what a lock per queue could give back) {:.1} ms/s",
        parts.join("; "),
        ms(cross) / seconds,
    );
}
