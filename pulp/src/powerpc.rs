//! 32-bit PowerPC with AltiVec (pulp `nightly` feature).
//!
//! Rust's AltiVec intrinsics are still unstable; this module is only available
//! with `--features nightly` on a nightly toolchain.
//!
//! AltiVec has 8-, 16- and 32-bit integers and `f32`. What it lacks is done one
//! lane at a time by [`Scalar128b`], with the same results: everything on `f64`,
//! arithmetic on 64-bit integers, division and square roots (AltiVec only
//! estimates those).
//!
//! With the feature `std` the processor is asked through
//! `is_powerpc_feature_detected!`. Without it only the target features known at
//! compile time count; a program that has its own way of asking can make
//! [`Arch::AltiVec`] with [`AltiVec::new_unchecked`].
//!
//! Denormals: AltiVec flushes them to zero when the NJ bit of VSCR is set. This
//! module neither reads nor changes that bit.

use super::*;
use core::arch::asm;
use core::arch::powerpc::*;
use core::mem::transmute;

simd_type!({
	/// AltiVec token.
	#[allow(missing_docs)]
	pub struct AltiVec {
		pub altivec: f!("altivec"),
	}
});

type U8 = vector_unsigned_char;
type I8 = vector_signed_char;
type U16 = vector_unsigned_short;
type I16 = vector_signed_short;
type U32 = vector_unsigned_int;
type I32 = vector_signed_int;
type F32 = vector_float;

// Safety, for every `unsafe` here: an `AltiVec` token proves that the processor
// has the instructions, and the transmutes are between types of 16 bytes for
// which every bit pattern is valid.

/// Operations on two vectors: `name(lane: vector) -> lane of the result = |a, b| body`.
macro_rules! binop {
	($($func: ident($ty: ident: $v: ty) -> $out: ident = |$a: ident, $b: ident| $body: expr;)*) => {
		paste! {$(
			#[inline(always)]
			fn [<$func _ $ty s>](self, $a: Self::[<$ty s>], $b: Self::[<$ty s>]) -> Self::[<$out s>] {
				unsafe {
					let ($a, $b): ($v, $v) = (transmute($a), transmute($b));
					transmute($body)
				}
			}
		)*}
	};
}

/// The same operation for several types of lanes.
macro_rules! binop_all {
	($func: ident, $op: ident, $($ty: ident: $v: ty => $out: ident),* $(,)?) => {
		binop!($($func($ty: $v) -> $out = |a, b| $op(a, b);)*);
	};
}

/// The four orders from "greater than".
macro_rules! orders {
	($($ty: ident: $v: ty => $out: ident),* $(,)?) => {
		binop!($(
			greater_than($ty: $v) -> $out = |a, b| vec_cmpgt(a, b);
			less_than($ty: $v) -> $out = |a, b| vec_cmpgt(b, a);
			greater_than_or_equal($ty: $v) -> $out = |a, b| not(transmute(vec_cmpgt(b, a)));
			less_than_or_equal($ty: $v) -> $out = |a, b| not(transmute(vec_cmpgt(a, b)));
		)*);
	};
}

macro_rules! splat {
	($($ty: ident),*) => {
		paste! {$(
			#[inline(always)]
			fn [<splat_ $ty s>](self, value: $ty) -> Self::[<$ty s>] {
				unsafe { transmute(vec_splats(value)) }
			}
		)*}
	};
}

macro_rules! not {
	($($ty: ident),*) => {
		paste! {$(
			#[inline(always)]
			fn [<not_ $ty s>](self, a: Self::[<$ty s>]) -> Self::[<$ty s>] {
				unsafe { transmute(not(transmute(a))) }
			}
		)*}
	};
}

/// What AltiVec cannot do, one lane at a time.
macro_rules! scalar {
	($(fn $func: ident($($arg: ident: $ty: ty),*) -> $out: ty;)*) => {
		$(
			#[inline(always)]
			fn $func(self, $($arg: $ty),*) -> $out {
				Scalar128b.$func($($arg),*)
			}
		)*
	};
}

macro_rules! scalar_binop {
	($($func: ident($($ty: ident => $out: ident),*);)*) => {
		paste! {$($(
			#[inline(always)]
			fn [<$func _ $ty s>](self, a: Self::[<$ty s>], b: Self::[<$ty s>]) -> Self::[<$out s>] {
				Scalar128b.[<$func _ $ty s>](a, b)
			}
		)*)*}
	};
}

/// Loads and stores of a part of a vector. (The defaults go through the masks,
/// and take the length of the slice modulo 256 for bytes.)
macro_rules! partial {
	($($ty: ident),*) => {
		paste! {$(
			#[inline(always)]
			fn [<partial_load_ $ty s>](self, slice: &[$ty]) -> Self::[<$ty s>] {
				Scalar128b.[<partial_load_ $ty s>](slice)
			}

			#[inline(always)]
			fn [<partial_store_ $ty s>](self, slice: &mut [$ty], values: Self::[<$ty s>]) {
				Scalar128b.[<partial_store_ $ty s>](slice, values)
			}
		)*}
	};
}

macro_rules! mask_ptr {
	($($ty: ident: $mask: ident),*) => {
		paste! {$(
			#[inline(always)]
			unsafe fn [<mask_load_ptr_ $ty s>](
				self,
				mask: MemMask<Self::[<$mask s>]>,
				ptr: *const $ty,
			) -> Self::[<$ty s>] {
				unsafe { Scalar128b.[<mask_load_ptr_ $ty s>](mask, ptr) }
			}

			#[inline(always)]
			unsafe fn [<mask_store_ptr_ $ty s>](
				self,
				mask: MemMask<Self::[<$mask s>]>,
				ptr: *mut $ty,
				values: Self::[<$ty s>],
			) {
				unsafe { Scalar128b.[<mask_store_ptr_ $ty s>](mask, ptr, values) }
			}
		)*}
	};
}

#[inline(always)]
unsafe fn not(a: U32) -> U32 {
	unsafe { vec_nor(a, a) }
}

/// Operations on `f32` that `core::arch` lacks.
macro_rules! float_ops {
	($($name: ident: $instruction: literal -> $out: ty;)*) => {
		$(
			#[inline]
			#[target_feature(enable = "altivec")]
			unsafe fn $name(a: F32, b: F32) -> $out {
				let result;
				unsafe {
					asm!(concat!($instruction, " {}, {}, {}"), lateout(vreg) result, in(vreg) a, in(vreg) b,
						options(pure, nomem, nostack, preserves_flags));
				}
				result
			}
		)*
	};
}

float_ops! {
	// With a NaN in a lane, the lane of the result is a NaN.
	min_f32: "vminfp" -> F32;
	max_f32: "vmaxfp" -> F32;
	equal_f32: "vcmpeqfp" -> U32;
	greater_than_f32: "vcmpgtfp" -> U32;
}

/// What a shift counts with. The instructions count modulo 32, but `vec_sl` and
/// `vec_sr` of `core::arch` are undefined for counts from 32 to 127 (they reduce
/// them modulo 128). LLVM drops the mask again.
#[inline(always)]
unsafe fn shift_count(amount: u32x4) -> U32 {
	unsafe { vec_and(transmute::<_, U32>(amount), vec_splats(31u32)) }
}

/// The low 32 bits of the products. AltiVec multiplies 16 bits.
#[inline(always)]
unsafe fn mul_u32(a: U32, b: U32) -> U32 {
	unsafe {
		let sixteen = vec_splats(16u32);
		let swapped: U16 = transmute(vec_rl(b, sixteen));
		let (a, b): (U16, U16) = (transmute(a), transmute(b));
		let cross: U32 = vec_msum(a, swapped, vec_splats(0u32));
		let low: U32 = vec_mulo(a, b);
		vec_add(low, vec_sl(cross, sixteen))
	}
}

#[inline(always)]
unsafe fn mul_f32(a: F32, b: F32) -> F32 {
	// Adding -0.0 changes nothing, and not the sign of a zero either.
	unsafe { vec_madd(a, b, vec_splats(-0.0f32)) }
}

/// `[x0, x1, x2, x3]` to `[x1, x0, x3, x2]`.
#[inline(always)]
unsafe fn swap_pairs(a: F32) -> F32 {
	const INDEX: u8x16 = u8x16(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
	unsafe { vec_perm(a, a, transmute::<u8x16, U8>(INDEX)) }
}

/// `[x0, x1, x2, x3]` to `[x0, x0, x2, x2]`.
#[inline(always)]
unsafe fn real_parts(a: F32) -> F32 {
	const INDEX: u8x16 = u8x16(0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11);
	unsafe { vec_perm(a, a, transmute::<u8x16, U8>(INDEX)) }
}

/// `[x0, x1, x2, x3]` to `[x1, x1, x3, x3]`.
#[inline(always)]
unsafe fn imaginary_parts(a: F32) -> F32 {
	const INDEX: u8x16 = u8x16(4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15);
	unsafe { vec_perm(a, a, transmute::<u8x16, U8>(INDEX)) }
}

#[inline(always)]
unsafe fn flip(a: F32, signs: f32x4) -> F32 {
	unsafe {
		transmute(vec_xor(
			transmute::<F32, U32>(a),
			transmute::<f32x4, U32>(signs),
		))
	}
}

/// The signs that turn `[im, im]` into what a product, and a product with a
/// conjugate, need.
const MUL: f32x4 = f32x4(-0.0, 0.0, -0.0, 0.0);
const CONJ_MUL: f32x4 = f32x4(0.0, -0.0, 0.0, -0.0);

/// `a * b`, or `conj(a) * b`.
#[inline(always)]
unsafe fn complex_mul(a: f32x4, b: f32x4, signs: f32x4) -> f32x4 {
	unsafe {
		let (a, b): (F32, F32) = (transmute(a), transmute(b));
		let im = mul_f32(flip(imaginary_parts(a), signs), swap_pairs(b));
		transmute(vec_madd(real_parts(a), b, im))
	}
}

/// `a * b + c`, or `conj(a) * b + c`.
#[inline(always)]
unsafe fn complex_mul_add(a: f32x4, b: f32x4, c: f32x4, signs: f32x4) -> f32x4 {
	unsafe {
		let (a, b, c): (F32, F32, F32) = (transmute(a), transmute(b), transmute(c));
		let im = vec_madd(flip(imaginary_parts(a), signs), swap_pairs(b), c);
		transmute(vec_madd(real_parts(a), b, im))
	}
}

/// Reduces the lanes to one: the first and second half, then what is left (the
/// order of `Scalar128b`). AltiVec has no operation across the lanes of `f32`.
macro_rules! reduce {
	($($name: ident, $pairs: ident, $op: expr;)*) => {
		$(
			#[inline(always)]
			fn $pairs(self, a: Self::c32s) -> c32 {
				unsafe {
					let a: F32 = transmute(a);
					let halves: [c32; 2] = transmute($op(a, vec_sld::<_, 8>(a, a)));
					halves[0]
				}
			}

			#[inline(always)]
			fn $name(self, a: Self::f32s) -> f32 {
				unsafe {
					let a: F32 = transmute(a);
					let a = $op(a, vec_sld::<_, 8>(a, a));
					let lanes: [f32; 4] = transmute($op(a, vec_sld::<_, 4>(a, a)));
					lanes[0]
				}
			}
		)*
	};
}

/// Byte `i` of a vector rotated right by `n` bytes is byte `ROTATE[n][i]`.
static ROTATE: [u8x16; 4] = [
	u8x16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
	u8x16(12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
	u8x16(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7),
	u8x16(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3),
];

impl crate::seal::Seal for AltiVec {}
impl Simd for AltiVec {
	type c32s = f32x4;
	type c64s = f64x2;
	type f32s = f32x4;
	type f64s = f64x2;
	type i16s = i16x8;
	type i32s = i32x4;
	type i64s = i64x2;
	type i8s = i8x16;
	type m16s = m16x8;
	type m32s = m32x4;
	type m64s = m64x2;
	type m8s = m8x16;
	type u16s = u16x8;
	type u32s = u32x4;
	type u64s = u64x2;
	type u8s = u8x16;

	// The ABI of AIX, which classic Mac OS and AIX targets use, keeps v20 to
	// v31 reserved.
	const REGISTER_COUNT: usize = if cfg!(any(target_os = "aix", target_vendor = "apple")) {
		20
	} else {
		32
	};

	binop_all!(add, vec_add, u8: U8 => u8, u16: U16 => u16, u32: U32 => u32, f32: F32 => f32, c32: F32 => c32);

	binop_all!(
		sub, vec_sub, u8: U8 => u8, i8: I8 => i8, u16: U16 => u16, i16: I16 => i16,
		u32: U32 => u32, i32: I32 => i32, f32: F32 => f32, c32: F32 => c32,
	);

	binop! {
		mul(u16: U16) -> u16 = |a, b| vec_mladd(a, b, vec_splats(0u16));
		mul(i16: I16) -> i16 = |a, b| vec_mladd(a, b, vec_splats(0i16));
		mul(u32: U32) -> u32 = |a, b| mul_u32(a, b);
		mul(i32: U32) -> i32 = |a, b| mul_u32(a, b);
		mul(f32: F32) -> f32 = |a, b| mul_f32(a, b);
		mul(c32: f32x4) -> c32 = |a, b| complex_mul(a, b, MUL);
		conj_mul(c32: f32x4) -> c32 = |a, b| complex_mul(a, b, CONJ_MUL);
	}

	binop_all!(and, vec_and, u8: U8 => u8, u16: U16 => u16, u32: U32 => u32, u64: U32 => u64);

	binop_all!(or, vec_or, u8: U8 => u8, u16: U16 => u16, u32: U32 => u32, u64: U32 => u64);

	binop_all!(xor, vec_xor, u8: U8 => u8, u16: U16 => u16, u32: U32 => u32, u64: U32 => u64);

	not!(m8, u8, m16, u16, m32, u32, m64, u64);

	binop_all!(equal, vec_cmpeq, u8: U8 => m8, u16: U16 => m16, u32: U32 => m32);

	binop_all!(equal, equal_f32, f32: F32 => m32, c32: F32 => m32);

	orders!(u8: U8 => m8, i8: I8 => m8, u16: U16 => m16, i16: I16 => m16, u32: U32 => m32, i32: I32 => m32);

	// Not from one another: with a NaN all four are false.
	binop! {
		greater_than(f32: F32) -> m32 = |a, b| greater_than_f32(a, b);
		less_than(f32: F32) -> m32 = |a, b| greater_than_f32(b, a);
		greater_than_or_equal(f32: F32) -> m32 = |a, b| vec_cmpge(a, b);
		less_than_or_equal(f32: F32) -> m32 = |a, b| vec_cmpge(b, a);
	}

	binop_all!(
		min, vec_min, u8: U8 => u8, i8: I8 => i8, u16: U16 => u16, i16: I16 => i16,
		u32: U32 => u32, i32: I32 => i32,
	);

	binop_all!(min, min_f32, f32: F32 => f32);

	binop_all!(
		max, vec_max, u8: U8 => u8, i8: I8 => i8, u16: U16 => u16, i16: I16 => i16,
		u32: U32 => u32, i32: I32 => i32,
	);

	binop_all!(max, max_f32, f32: F32 => f32);

	splat!(u8, i8, u16, i16, u32, i32, f32);

	scalar_binop! {
		add(u64 => u64, f64 => f64, c64 => c64);
		sub(u64 => u64, i64 => i64, f64 => f64, c64 => c64);
		mul(u64 => u64, i64 => i64, f64 => f64, c64 => c64);
		conj_mul(c64 => c64);
		div(f32 => f32, f64 => f64);
		equal(u64 => m64, f64 => m64);
		greater_than(u64 => m64, i64 => m64, f64 => m64);
		greater_than_or_equal(u64 => m64, i64 => m64, f64 => m64);
		less_than(u64 => m64, i64 => m64, f64 => m64);
		less_than_or_equal(u64 => m64, i64 => m64, f64 => m64);
		min(u64 => u64, i64 => i64, f64 => f64);
		max(u64 => u64, i64 => i64, f64 => f64);
	}

	scalar! {
		fn splat_u64s(value: u64) -> Self::u64s;
		fn splat_i64s(value: i64) -> Self::i64s;
		fn splat_f64s(value: f64) -> Self::f64s;
		fn splat_c64s(value: c64) -> Self::c64s;
		fn splat_c32s(value: c32) -> Self::c32s;
		fn sqrt_f32s(a: Self::f32s) -> Self::f32s;
		fn sqrt_f64s(a: Self::f64s) -> Self::f64s;
		fn abs2_c64s(a: Self::c64s) -> Self::c64s;
		fn abs_max_c64s(a: Self::c64s) -> Self::c64s;
		fn conj_c64s(a: Self::c64s) -> Self::c64s;
		fn neg_c64s(a: Self::c64s) -> Self::c64s;
		fn swap_re_im_c64s(a: Self::c64s) -> Self::c64s;
		fn conj_mul_add_c64s(a: Self::c64s, b: Self::c64s, c: Self::c64s) -> Self::c64s;
		fn mul_add_c64s(a: Self::c64s, b: Self::c64s, c: Self::c64s) -> Self::c64s;
		fn mul_add_f64s(a: Self::f64s, b: Self::f64s, c: Self::f64s) -> Self::f64s;
		fn mul_add_e_f64s(a: Self::f64s, b: Self::f64s, c: Self::f64s) -> Self::f64s;
		fn negate_mul_add_f64s(a: Self::f64s, b: Self::f64s, c: Self::f64s) -> Self::f64s;
		fn negate_mul_add_e_f64s(a: Self::f64s, b: Self::f64s, c: Self::f64s) -> Self::f64s;
		fn reduce_max_c64s(a: Self::c64s) -> c64;
		fn reduce_max_f64s(a: Self::f64s) -> f64;
		fn reduce_min_c64s(a: Self::c64s) -> c64;
		fn reduce_min_f64s(a: Self::f64s) -> f64;
		fn reduce_product_f64s(a: Self::f64s) -> f64;
		fn reduce_sum_c64s(a: Self::c64s) -> c64;
		fn reduce_sum_f64s(a: Self::f64s) -> f64;
		fn rotate_right_c64s(a: Self::c64s, amount: usize) -> Self::c64s;
		fn widening_mul_u32s(a: Self::u32s, b: Self::u32s) -> (Self::u32s, Self::u32s);
	}

	partial!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

	mask_ptr!(u8: m8, u16: m16, u32: m32, u64: m64, c32: m32, c64: m64);

	reduce! {
		reduce_sum_f32s, reduce_sum_c32s, vec_add;
		reduce_min_f32s, reduce_min_c32s, min_f32;
		reduce_max_f32s, reduce_max_c32s, max_f32;
	}

	#[inline(always)]
	fn reduce_product_f32s(self, a: Self::f32s) -> f32 {
		unsafe {
			let a: F32 = transmute(a);
			let a = mul_f32(a, vec_sld::<_, 8>(a, a));
			let lanes: [f32; 4] = transmute(mul_f32(a, vec_sld::<_, 4>(a, a)));
			lanes[0]
		}
	}

	#[inline(always)]
	fn equal_c64s(self, a: Self::c64s, b: Self::c64s) -> Self::m64s {
		self.equal_f64s(a, b)
	}

	#[inline(always)]
	fn mul_add_f32s(self, a: Self::f32s, b: Self::f32s, c: Self::f32s) -> Self::f32s {
		unsafe { transmute(vec_madd(transmute::<_, F32>(a), transmute(b), transmute(c))) }
	}

	#[inline(always)]
	fn mul_add_e_f32s(self, a: Self::f32s, b: Self::f32s, c: Self::f32s) -> Self::f32s {
		self.mul_add_f32s(a, b, c)
	}

	#[inline(always)]
	fn mul_add_c32s(self, a: Self::c32s, b: Self::c32s, c: Self::c32s) -> Self::c32s {
		unsafe { complex_mul_add(a, b, c, MUL) }
	}

	#[inline(always)]
	fn conj_mul_add_c32s(self, a: Self::c32s, b: Self::c32s, c: Self::c32s) -> Self::c32s {
		unsafe { complex_mul_add(a, b, c, CONJ_MUL) }
	}

	#[inline(always)]
	fn conj_c32s(self, a: Self::c32s) -> Self::c32s {
		self.xor_f32s(a, CONJ_MUL)
	}

	#[inline(always)]
	fn neg_c32s(self, a: Self::c32s) -> Self::c32s {
		self.neg_f32s(a)
	}

	#[inline(always)]
	fn swap_re_im_c32s(self, a: Self::c32s) -> Self::c32s {
		unsafe { transmute(swap_pairs(transmute(a))) }
	}

	#[inline(always)]
	fn abs2_c32s(self, a: Self::c32s) -> Self::c32s {
		let squares = self.mul_f32s(a, a);
		self.add_f32s(squares, self.swap_re_im_c32s(squares))
	}

	#[inline(always)]
	fn abs_max_c32s(self, a: Self::c32s) -> Self::c32s {
		let a = self.abs_f32s(a);
		self.max_f32s(a, self.swap_re_im_c32s(a))
	}

	#[inline(always)]
	fn select_u32s(
		self,
		mask: Self::m32s,
		if_true: Self::u32s,
		if_false: Self::u32s,
	) -> Self::u32s {
		unsafe {
			let mask: U32 = transmute(mask);
			transmute(vec_sel(
				transmute::<_, U32>(if_false),
				transmute(if_true),
				mask,
			))
		}
	}

	#[inline(always)]
	fn select_u64s(
		self,
		mask: Self::m64s,
		if_true: Self::u64s,
		if_false: Self::u64s,
	) -> Self::u64s {
		unsafe {
			let mask: U32 = transmute(mask);
			transmute(vec_sel(
				transmute::<_, U32>(if_false),
				transmute(if_true),
				mask,
			))
		}
	}

	#[inline(always)]
	fn rotate_right_u32s(self, a: Self::u32s, amount: usize) -> Self::u32s {
		unsafe {
			let a: U32 = transmute(a);
			transmute(vec_perm(a, a, transmute::<u8x16, U8>(ROTATE[amount % 4])))
		}
	}

	#[inline(always)]
	fn rotate_right_u64s(self, a: Self::u64s, amount: usize) -> Self::u64s {
		cast!(self.rotate_right_u32s(cast!(a), 2 * (amount % 2)))
	}

	#[inline(always)]
	fn rotate_right_c32s(self, a: Self::c32s, amount: usize) -> Self::c32s {
		cast!(self.rotate_right_u32s(cast!(a), 2 * (amount % 2)))
	}

	#[inline(always)]
	fn wrapping_dyn_shl_u32s(self, a: Self::u32s, amount: Self::u32s) -> Self::u32s {
		unsafe { transmute(vec_sl(transmute::<_, U32>(a), shift_count(amount))) }
	}

	#[inline(always)]
	fn wrapping_dyn_shr_u32s(self, a: Self::u32s, amount: Self::u32s) -> Self::u32s {
		unsafe { transmute(vec_sr(transmute::<_, U32>(a), shift_count(amount))) }
	}

	#[inline(always)]
	fn vectorize<Op: WithSimd>(self, op: Op) -> Op::Output {
		struct Impl<Op> {
			this: AltiVec,
			op: Op,
		}
		impl<Op: WithSimd> crate::NullaryFnOnce for Impl<Op> {
			type Output = Op::Output;

			#[inline(always)]
			fn call(self) -> Self::Output {
				self.op.with_simd(self.this)
			}
		}
		self.vectorize(Impl { this: self, op })
	}
}

impl AltiVec {
	/// Adds the products of each four bytes of `a` and `b` to a lane of `sum`:
	/// `sum[i] + a[4i] * b[4i] + .. + a[4i + 3] * b[4i + 3]` (`vmsummbm`), which
	/// wraps around.
	#[inline(always)]
	pub fn sum_of_products_i8x16(self, a: i8x16, b: u8x16, sum: i32x4) -> i32x4 {
		unsafe {
			transmute(vec_msum(
				transmute::<_, I8>(a),
				transmute::<_, U8>(b),
				transmute::<_, I32>(sum),
			))
		}
	}

	/// Adds the products of each two lanes of `a` and `b` to a lane of `sum`
	/// (`vmsumshm`), which wraps around.
	#[inline(always)]
	pub fn sum_of_products_i16x8(self, a: i16x8, b: i16x8, sum: i32x4) -> i32x4 {
		unsafe {
			transmute(vec_msum(
				transmute::<_, I16>(a),
				transmute::<_, I16>(b),
				transmute::<_, I32>(sum),
			))
		}
	}
}

/// powerpc arch
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Arch {
	Scalar,
	AltiVec(AltiVec),
}

impl Arch {
	/// Detects the best available instruction set.
	#[inline]
	pub fn new() -> Self {
		if let Some(simd) = AltiVec::try_new() {
			return Self::AltiVec(simd);
		}
		Self::Scalar
	}

	/// Runs `op` with this instruction set.
	#[inline(always)]
	pub fn dispatch<Op: WithSimd>(self, op: Op) -> Op::Output {
		match self {
			Arch::AltiVec(simd) => Simd::vectorize(simd, op),
			Arch::Scalar => Simd::vectorize(Scalar, op),
		}
	}
}

impl Default for Arch {
	#[inline]
	fn default() -> Self {
		Self::new()
	}
}
