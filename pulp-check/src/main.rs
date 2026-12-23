use pulp::*;
use std::fmt::Debug;
struct Rng(u64);
impl Rng {
	fn next(&mut self) -> u32 {
		self.0 ^= self.0 << 13;
		self.0 ^= self.0 >> 7;
		self.0 ^= self.0 << 17;
		(self.0 >> 16) as u32
	}
	fn bits(&mut self) -> [u32; 4] {
		[0; 4].map(|_| match self.next() % 8 {
			0 => 0,
			1 => u32::MAX,
			2 => 0x8000_0000,
			3 => 0x7FFF_7FFF,
			_ => self.next(),
		})
	}
	/// Floats of many sizes; `odd` adds NaN, infinities, zeros and denormals.
	fn floats(&mut self, odd: bool) -> [f32; 4] {
		[0; 4].map(|_| match self.next() % 16 {
			0 if odd => f32::NAN,
			1 if odd => f32::INFINITY,
			2 if odd => f32::NEG_INFINITY,
			3 if odd => -0.0,
			4 if odd => 0.0,
			5 if odd => f32::from_bits(self.next() & 0x807F_FFFF),
			_ => f32::from_bits(self.next() % (40 << 23) + (107 << 23) | self.next() << 31),
		})
	}
	fn doubles(&mut self) -> [f64; 2] {
		[0; 2].map(|_| self.next() as i32 as f64 / 1024.0)
	}
}
const R: Scalar128b = Scalar128b;
/// The same bytes; two NaN lanes count as equal whatever their bits.
fn same<A: Copy + Debug, B: Copy + Debug>(
	name: &str,
	a: A,
	b: B,
	float: bool,
	bad: &mut Vec<String>,
) {
	assert_eq!(size_of::<A>(), size_of::<B>());
	let n = size_of::<A>();
	let (x, y) = unsafe {
		(
			std::slice::from_raw_parts(&a as *const A as *const u8, n),
			std::slice::from_raw_parts(&b as *const B as *const u8, n),
		)
	};
	let nan = |b: &[u8]| f32::from_ne_bytes(b.try_into().unwrap()).is_nan();
	let ok = x == y
		|| float
			&& x.chunks(4)
				.zip(y.chunks(4))
				.all(|(p, q)| p == q || nan(p) && nan(q));
	if !ok && !bad.iter().any(|b| b.starts_with(&format!("{name}:"))) {
		bad.push(format!("{name}: {a:?}, not {b:?}"));
	}
}
struct Check<'a>(&'a mut Rng, &'a mut Vec<String>, &'a mut u32);
impl WithSimd for Check<'_> {
	type Output = ();
	#[inline(always)]
	fn with_simd<S: Simd>(self, s: S) {
		let Check(rng, bad, count) = self;
		if S::U32_LANES != 4 {
			bad.push("not 128 bits".into());
			return;
		}
		macro_rules! c {
			($v:expr) => {{
				let v = $v;
				unsafe { std::mem::transmute_copy(&v) }
			}};
		}
		macro_rules! ck { ($fl:expr, $f:ident($($a:expr),*)) => {{ *count += 1; same(stringify!($f), s.$f($(c!($a)),*), R.$f($(c!($a)),*), $fl, bad); }} }
		let (a, b) = (rng.bits(), rng.bits());
		let b = if rng.next() % 4 == 0 {
			[a[0], b[1], a[2], b[3]]
		} else {
			b
		};
		macro_rules! ints { ($($f:ident)*) => { $(ck!(false, $f(a, b));)* } }
		macro_rules! un { ($($f:ident)*) => { $(ck!(false, $f(a));)* } }
		ints!(add_u8s add_i8s add_u16s add_i16s add_u32s add_i32s add_u64s add_i64s sub_u8s sub_i8s sub_u16s sub_i16s sub_u32s sub_i32s sub_u64s sub_i64s
            mul_u16s mul_i16s mul_u32s mul_i32s mul_u64s mul_i64s and_u8s and_i8s and_u16s and_u32s and_u64s and_f32s or_u8s or_u16s or_i16s or_u32s or_u64s xor_u8s xor_u16s xor_u32s xor_i32s xor_u64s xor_f64s
            min_u8s min_i8s min_u16s min_i16s min_u32s min_i32s min_u64s min_i64s max_u8s max_i8s max_u16s max_i16s max_u32s max_i32s max_u64s max_i64s
            wrapping_dyn_shl_u32s wrapping_dyn_shr_u32s);
		macro_rules! cmp { ($($t:ident)*) => { pastes!($($t)*); } }
		macro_rules! pastes { ($($t:ident)*) => { $(cmps!($t);)* } }
		macro_rules! cmps {
            (u8) => { ints!(equal_u8s greater_than_u8s greater_than_or_equal_u8s less_than_u8s less_than_or_equal_u8s) }; (i8) => { ints!(equal_i8s greater_than_i8s greater_than_or_equal_i8s less_than_i8s less_than_or_equal_i8s) };
            (u16) => { ints!(equal_u16s greater_than_u16s greater_than_or_equal_u16s less_than_u16s less_than_or_equal_u16s) }; (i16) => { ints!(equal_i16s greater_than_i16s greater_than_or_equal_i16s less_than_i16s less_than_or_equal_i16s) };
            (u32) => { ints!(equal_u32s greater_than_u32s greater_than_or_equal_u32s less_than_u32s less_than_or_equal_u32s) }; (i32) => { ints!(equal_i32s greater_than_i32s greater_than_or_equal_i32s less_than_i32s less_than_or_equal_i32s) };
            (u64) => { ints!(equal_u64s greater_than_u64s greater_than_or_equal_u64s less_than_u64s less_than_or_equal_u64s) }; (i64) => { ints!(equal_i64s greater_than_i64s greater_than_or_equal_i64s less_than_i64s less_than_or_equal_i64s) };
        }
		cmp!(u8 i8 u16 i16 u32 i32 u64 i64);
		for n in [0u32, 1, 16, 31, 32, 33, 48, 127, 128, u32::MAX - 15] {
			ck!(false, wrapping_dyn_shl_u32s(a, [n; 4]));
			ck!(false, wrapping_dyn_shr_u32s(a, [n; 4]));
		}
		{
			same(
				"shl by constants",
				s.wrapping_dyn_shl_u32s(c!(a), s.splat_u32s(48)),
				R.wrapping_dyn_shl_u32s(c!(a), R.splat_u32s(48)),
				false,
				bad,
			);
		}
		un!(not_u8s not_u16s not_u32s not_u64s not_i32s not_f32s neg_f32s abs_f32s conj_c32s neg_c32s swap_re_im_c32s);
		let (wa, wr): ((S::u32s, S::u32s), _) = (
			s.widening_mul_u32s(c!(a), c!(b)),
			R.widening_mul_u32s(c!(a), c!(b)),
		);
		same("widening_mul lo", wa.0, wr.0, false, bad);
		same("widening_mul hi", wa.1, wr.1, false, bad);
		for n in 0..9usize {
			ck!(false, rotate_right_u32s(a, n));
			ck!(false, rotate_left_u32s(a, n));
			ck!(false, rotate_right_u64s(a, n));
			ck!(false, rotate_right_c32s(a, n));
			ck!(false, rotate_left_c32s(a, n));
			ck!(false, rotate_left_f64s(a, n));
		}
		{
			let mask = s.greater_than_u32s(c!(a), c!(b));
			let rm = R.greater_than_u32s(c!(a), c!(b));
			let d = rng.bits();
			same(
				"select_u32s",
				s.select_u32s(mask, c!(a), c!(d)),
				R.select_u32s(rm, c!(a), c!(d)),
				false,
				bad,
			);
			same(
				"first_true_m32s",
				s.first_true_m32s(mask),
				R.first_true_m32s(rm),
				false,
				bad,
			);
			let m = s.equal_u64s(c!(a), c!(b));
			same(
				"select_u64s",
				s.select_u64s(m, c!(a), c!(d)),
				R.select_u64s(R.equal_u64s(c!(a), c!(b)), c!(a), c!(d)),
				false,
				bad,
			);
		}
		ck!(false, splat_u8s(a[0] as u8));
		ck!(false, splat_i8s(a[0] as i8));
		ck!(false, splat_u16s(a[0] as u16));
		ck!(false, splat_i16s(a[0] as i16));
		ck!(false, splat_u32s(a[0]));
		ck!(false, splat_i32s(a[0] as i32));
		ck!(false, splat_u64s((a[0] as u64) << 32 | a[1] as u64));
		ck!(false, splat_f32s(f32::from_bits(a[0] & 0x7FBF_FFFF)));
		// every length and start of a part of a vector
		let bytes: Vec<u8> = (0..64).map(|_| rng.next() as u8).collect();
		let at = rng.next() as usize % 17;
		for n in 0..=20 {
			let p = &bytes[at..at + n];
			same(
				"partial_load_u8s",
				s.partial_load_u8s(p),
				R.partial_load_u8s(p),
				false,
				bad,
			);
			let q: Vec<i8> = p.iter().map(|&b| b as i8).collect();
			same(
				"partial_load_i8s",
				s.partial_load_i8s(&q),
				R.partial_load_i8s(&q),
				false,
				bad,
			);
			let (mut x, mut y) = (vec![7i8; n], vec![7i8; n]);
			s.partial_store_i8s(&mut x, c!(a));
			R.partial_store_i8s(&mut y, c!(a));
			if x != y {
				bad.push(format!("partial_store_i8s: {n}"));
			}
			if n <= 6 {
				let w = [a, b].concat();
				same(
					"partial_load_u32s",
					s.partial_load_u32s(&w[..n]),
					R.partial_load_u32s(&w[..n]),
					false,
					bad,
				);
				let (mut x, mut y) = (vec![7u32; n], vec![7u32; n]);
				s.partial_store_u32s(&mut x, c!(a));
				R.partial_store_u32s(&mut y, c!(a));
				if x != y {
					bad.push(format!("partial_store_u32s: {n}"));
				}
			}
		}
		{
			let big = [9u8; 256];
			same(
				"partial_load_u8s of 256",
				s.partial_load_u8s(&big),
				R.partial_load_u8s(&big),
				false,
				bad,
			);
		}
		// floats
		for odd in [false, true] {
			let (a, b, d) = (rng.floats(odd), rng.floats(odd), rng.floats(odd));
			let b = if rng.next() % 4 == 0 {
				[a[0], b[1], b[2], a[3]]
			} else {
				b
			};
			macro_rules! fl { ($($f:ident)*) => { $(ck!(true, $f(a, b));)* } }
			fl!(add_f32s sub_f32s mul_f32s div_f32s add_c32s sub_c32s equal_f32s greater_than_f32s greater_than_or_equal_f32s less_than_f32s less_than_or_equal_f32s);
			ck!(true, mul_add_f32s(a, b, d));
			ck!(true, negate_mul_add_f32s(a, b, d));
			ck!(true, sqrt_f32s(a));
			if !odd {
				fl!(min_f32s max_f32s conj_mul_c32s);
				ck!(true, mul_add_c32s(a, b, d));
				ck!(true, conj_mul_add_c32s(a, b, d));
				ck!(true, abs2_c32s(a));
				ck!(true, abs_max_c32s(a));
				ck!(true, reduce_sum_f32s(a));
				ck!(true, reduce_product_f32s(a));
				ck!(true, reduce_min_f32s(a));
				ck!(true, reduce_max_f32s(a));
				ck!(true, reduce_sum_c32s(a));
				ck!(true, reduce_min_c32s(a));
				ck!(true, reduce_max_c32s(a));
				// Scalar128b rounds twice in a complex product: whole numbers do not round
				let i = |r: &mut Rng| [0; 4].map(|_| (r.next() % 2001) as f32 - 1000.0);
				let (x, y) = (i(rng), i(rng));
				ck!(true, mul_c32s(x, y));
			}
		}
		let (x, y, z) = (rng.doubles(), rng.doubles(), rng.doubles());
		ck!(false, add_f64s(x, y));
		ck!(false, sub_f64s(x, y));
		ck!(false, mul_f64s(x, y));
		ck!(false, mul_add_f64s(x, y, z));
		ck!(false, greater_than_f64s(x, y));
		ck!(false, min_f64s(x, y));
		ck!(false, reduce_sum_f64s(x));
		ck!(false, mul_c64s(x, y));
	}
}
/// pulp's own example of a dot product, with a tail.
struct Dot<'a>(&'a [f32], &'a [f32]);
impl WithSimd for Dot<'_> {
	type Output = f32;
	#[inline(always)]
	fn with_simd<S: Simd>(self, s: S) -> f32 {
		let ((a, at), (b, bt)) = (S::as_simd_f32s(self.0), S::as_simd_f32s(self.1));
		let ((a4, a1), (b4, b1)) = (as_arrays::<4, _>(a), as_arrays::<4, _>(b));
		let mut sums = [s.splat_f32s(0.0); 4];
		for (a, b) in a4.iter().zip(b4) {
			for i in 0..4 {
				sums[i] = s.mul_add_e_f32s(a[i], b[i], sums[i]);
			}
		}
		for (a, b) in a1.iter().zip(b1) {
			sums[0] = s.mul_add_e_f32s(*a, *b, sums[0]);
		}
		sums[1] = s.mul_add_e_f32s(s.partial_load_f32s(at), s.partial_load_f32s(bt), sums[1]);
		s.reduce_sum_f32s(s.add_f32s(s.add_f32s(sums[0], sums[1]), s.add_f32s(sums[2], sums[3])))
	}
}
#[inline(never)]
#[no_mangle]
fn dot_dispatch(arch: Arch, a: &[f32], b: &[f32]) -> f32 {
	arch.dispatch(Dot(a, b))
}
fn main() {
	let arch = Arch::new();
	println!("{arch:?}");
	let (mut rng, mut bad, mut n) = (Rng(0x1234_5678_9ABC_DEF1), Vec::new(), 0);
	if matches!(arch, Arch::Scalar) {
		println!("no vector unit: the backend is not checked");
	} else {
		for _ in 0..400 {
			arch.dispatch(Check(&mut rng, &mut bad, &mut n));
		}
	}
	for b in &bad {
		println!("BAD {b}");
	}
	let mut wrong = 0;
	for len in (0..70).chain([896, 4864, 9001]) {
		for start in 0..3 {
			let (a, b): (Vec<f32>, Vec<f32>) = (0..len + start)
				.map(|i| ((i * 7 % 31) as f32 - 15.0, (i * 5 % 17) as f32 - 8.0))
				.unzip();
			let (a, b) = (&a[start..], &b[start..]);
			wrong += (dot_dispatch(arch, a, b) != a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>())
				as u32;
		}
	}
	println!(
		"{n} comparisons, {} operations wrong; dot products wrong: {wrong}",
		bad.len()
	);
	println!(
		"{}",
		if bad.is_empty() && wrong == 0 {
			"pulp ok"
		} else {
			"pulp FAILED"
		}
	);
}
