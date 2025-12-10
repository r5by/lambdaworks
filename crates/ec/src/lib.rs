#![allow(clippy::op_ref)]
#![cfg_attr(not(feature = "std"), no_std)]
#[macro_use]
extern crate alloc;

pub mod reed_solomon;

pub mod utils;

#[cfg(feature = "std")]
pub mod errors;

