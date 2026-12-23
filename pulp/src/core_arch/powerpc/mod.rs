/// AltiVec (Apple's "Velocity Engine").
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Altivec {
	__private: (),
}

impl Altivec {
	/// # Safety
	/// The processor must have AltiVec, and the system must keep its registers.
	#[inline(always)]
	pub const unsafe fn new_unchecked() -> Self {
		Self { __private: () }
	}

	#[inline(always)]
	pub fn try_new() -> Option<Self> {
		if feature_detected!("altivec") {
			Some(Self { __private: () })
		} else {
			None
		}
	}

	#[inline(always)]
	pub fn is_available() -> bool {
		feature_detected!("altivec")
	}
}

impl ::core::fmt::Debug for Altivec {
	#[inline]
	fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> core::fmt::Result {
		f.write_str("Altivec")
	}
}
