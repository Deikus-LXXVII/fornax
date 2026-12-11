use serde_json::{json, Value};
use std::fmt;

#[derive(Debug, Clone)]
pub struct ValidationDetails {
    pub code: String,
    pub message: String,
    pub invalid_field: String,
    pub requested: Value,
    pub allowed: Value,
    pub hint: String,
}

#[derive(Debug, Clone)]
pub struct CapabilityValidationError {
    details: Box<ValidationDetails>,
}

impl std::ops::Deref for CapabilityValidationError {
    type Target = ValidationDetails;

    fn deref(&self) -> &ValidationDetails {
        &self.details
    }
}

impl CapabilityValidationError {
    pub fn new(
        code: &str,
        message: impl Into<String>,
        invalid_field: &str,
        requested: Value,
        allowed: Value,
        hint: impl Into<String>,
    ) -> Self {
        CapabilityValidationError {
            details: Box::new(ValidationDetails {
                code: code.to_string(),
                message: message.into(),
                invalid_field: invalid_field.to_string(),
                requested,
                allowed,
                hint: hint.into(),
            }),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ok": false,
            "validation_error": true,
            "code": self.code,
            "message": self.message,
            "invalid_field": self.invalid_field,
            "requested": self.requested,
            "allowed": self.allowed,
            "hint": self.hint,
        })
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        let text = |key: &str| value.get(key).and_then(Value::as_str).unwrap_or("").to_string();
        if value.get("validation_error") != Some(&Value::Bool(true)) {
            return None;
        }
        Some(CapabilityValidationError {
            details: Box::new(ValidationDetails {
                code: text("code"),
                message: text("message"),
                invalid_field: text("invalid_field"),
                requested: value.get("requested").cloned().unwrap_or(Value::Null),
                allowed: value.get("allowed").cloned().unwrap_or(Value::Null),
                hint: text("hint"),
            }),
        })
    }
}

impl fmt::Display for CapabilityValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CapabilityValidationError {}

pub type ValidationResult<T> = Result<T, CapabilityValidationError>;

#[derive(Debug, Clone)]
pub enum ToolError {
    Validation(CapabilityValidationError),
    Runtime(String),
}

impl From<CapabilityValidationError> for ToolError {
    fn from(error: CapabilityValidationError) -> Self {
        ToolError::Validation(error)
    }
}

impl From<rusqlite::Error> for ToolError {
    fn from(error: rusqlite::Error) -> Self {
        ToolError::Runtime(format!("database error: {error}"))
    }
}

impl From<String> for ToolError {
    fn from(message: String) -> Self {
        ToolError::Runtime(message)
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolError::Validation(error) => write!(formatter, "{error}"),
            ToolError::Runtime(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ToolError {}

pub type ToolResult<T> = Result<T, ToolError>;
