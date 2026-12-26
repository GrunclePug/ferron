//! Work in another thread, for what takes longer than a frame.

use std::thread::{self, JoinHandle};

use anyhow::{Result, anyhow};

/// Something that another thread makes.
pub struct Worker<T> {
    thread: Option<JoinHandle<Result<T>>>,
}

impl<T> Default for Worker<T> {
    fn default() -> Self {
        Self { thread: None }
    }
}

impl<T: Send + 'static> Worker<T> {
    /// Start to make it.
    pub fn new(make: impl FnOnce() -> Result<T> + Send + 'static) -> Self {
        Self {
            thread: Some(thread::spawn(make)),
        }
    }

    /// Whether it is still at work, or has something that nobody has taken yet.
    pub fn is_busy(&self) -> bool {
        self.thread.is_some()
    }

    /// Take what it has made, once. If it is `patient`, it waits.
    pub fn take(&mut self, patient: bool) -> Result<Option<T>> {
        match self.thread.take() {
            Some(thread) if patient || thread.is_finished() => {
                let made = thread.join().map_err(|_| anyhow!("the thread stopped"))?;
                made.map(Some)
            }
            thread => {
                self.thread = thread;
                Ok(None)
            }
        }
    }
}

impl<T> Drop for Worker<T> {
    /// The driver must not be busy when the program ends.
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            // If it failed, nobody wants to know any more.
            let _ = thread.join();
        }
    }
}
