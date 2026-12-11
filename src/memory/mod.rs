//! Long-term memory (§11): one private SQLite file holding facts, entities, relations,
//! episodes, the profile and the writer queue. [`Store`] is the sync core shared by monod
//! and monoctl.

pub mod cli;
pub mod embed;
pub mod facade;
pub mod hermes;
pub mod recall;
pub mod schema;
pub mod secrets;
pub mod seed;
pub mod store;
pub mod writer;

pub use facade::{Memory, MemoryState, RECALL_DEADLINE, Recalled, Remembered};
pub use store::{
    Entity, EntityKind, FACT_MAX, Fact, FactKind, JOB_ATTEMPTS, JobStatus, NewFact, PROFILE_KEYS,
    PROFILE_VALUE_MAX, Store, normalize,
};

/// A memory failure. `Display` is short and never contains fact text.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MemoryError {
    /// SQLite failed.
    #[error("memory database: {0}")]
    Db(String),
    /// Input or stored data broke a rule.
    #[error("invalid memory input: {0}")]
    Invalid(String),
    /// A file or directory operation failed.
    #[error("memory file: {0}")]
    Io(String),
    /// The embedding model failed.
    #[error("embedding model: {0}")]
    Model(String),
    /// Memory is off: the database failed to open at startup.
    #[error("memory isn't available")]
    Disabled,
    /// Another connection held the database past the busy timeout; worth retrying later.
    #[error("memory database is busy")]
    Busy,
}

impl MemoryError {
    /// A one-word kind for `status`, with no detail.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Db(_) => "database",
            Self::Invalid(_) => "invalid",
            Self::Io(_) => "file",
            Self::Model(_) => "model",
            Self::Disabled => "off",
            Self::Busy => "busy",
        }
    }
}

impl From<rusqlite::Error> for MemoryError {
    fn from(e: rusqlite::Error) -> Self {
        use rusqlite::ErrorCode::{DatabaseBusy, DatabaseLocked};
        match e.sqlite_error_code() {
            Some(DatabaseBusy | DatabaseLocked) => Self::Busy,
            _ => Self::Db(e.to_string()),
        }
    }
}
