//! Particles that are followed on a thread of their own, while the picture goes on.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread;

use anyhow::{Result, bail};

/// Work for one thread at a time. `K` says what it is about.
pub struct Coming<K, T>(Option<(K, Receiver<Result<T>>)>);

impl<K: Copy + PartialEq, T: Send + 'static> Coming<K, T> {
    pub fn new() -> Self {
        Self(None)
    }

    /// The answer about `key`, as soon as it is there. `work` finds it, and is started if nothing else
    /// runs. With `patient` wait for it.
    ///
    /// # Errors
    ///
    /// If the work fails.
    pub fn take(
        &mut self,
        key: K,
        patient: bool,
        work: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<Option<T>> {
        let receiver = match self.0.take() {
            Some((other, receiver)) if other == key => receiver,
            // Nobody wants that one anymore, but two at a time would only be slower.
            Some((other, receiver))
                if !patient && matches!(receiver.try_recv(), Err(TryRecvError::Empty)) =>
            {
                self.0 = Some((other, receiver));
                return Ok(None);
            }
            _ => {
                let (sender, receiver) = channel();
                // It ends with this work, and nobody may be there to take the answer.
                thread::spawn(move || {
                    let _ = sender.send(work());
                });
                receiver
            }
        };
        let answer = if patient {
            receiver.recv().map_err(|_| TryRecvError::Disconnected)
        } else {
            receiver.try_recv()
        };
        match answer {
            Ok(answer) => answer.map(Some),
            Err(TryRecvError::Empty) => {
                self.0 = Some((key, receiver));
                Ok(None)
            }
            Err(TryRecvError::Disconnected) => bail!("the thread that follows particles is gone"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_wanted_comes() {
        let mut coming = Coming::new();
        assert_eq!(coming.take(1, true, || Ok(10)).unwrap(), Some(10));
        // The first of these waits until it is told to go on, and then nobody wants it anymore.
        let (go, wait) = channel::<()>();
        let slow = move || {
            wait.recv()?;
            Ok(20)
        };
        assert_eq!(coming.take(2, false, slow).unwrap(), None);
        assert_eq!(coming.take(3, false, || Ok(30)).unwrap(), None);
        go.send(()).unwrap();
        let mut answer = None;
        while answer.is_none() {
            answer = coming.take(3, false, || Ok(30)).unwrap();
            thread::yield_now();
        }
        assert_eq!(answer, Some(30));
        assert!(coming.take(4, true, || bail!("no")).is_err());
    }
}
