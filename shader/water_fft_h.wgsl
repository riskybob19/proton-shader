// Pass 1 of 2D GPU IFFT Ocean Solver (Horizontal 128-point Radix-2 DIT IFFT in SMEM):
// Transforms all 3 JONSWAP + TMA cascades (384x128) in parallel and writes intermediate
// horizontal complex rows into cloud_aux's idle [384..768, 256..384) scratch band.

var<workgroup> fft_h_a: array<vec4<f32>, 128>;
var<workgroup> fft_h_b: array<vec4<f32>, 128>;

fn fft_h_butterfly(a: vec4<f32>, b: vec4<f32>, tw: vec2<f32>, is_upper: bool) -> vec4<f32> {
    let bt = vec4(
        b.x * tw.x - b.y * tw.y,
        b.x * tw.y + b.y * tw.x,
        b.z * tw.x - b.w * tw.y,
        b.z * tw.y + b.w * tw.x,
    );
    return select(a + bt, a - bt, is_upper);
}

fn compute(input: ComputeInput) {
    let tid = input.local & 127u;
    let cascade = input.cell.x / FFT_N;
    let nz = input.cell.y;
    let valid = cascade < 3u && nz < FFT_N;

    let rev = reverseBits(tid) >> 25u;
    var init_val = vec4(0.0);
    if valid {
        init_val = fft_eval_spectrum_packed(tid, nz, cascade);
    }
    fft_h_a[rev] = init_val;
    workgroupBarrier();

    // 7 radix-2 DIT IFFT stages (N = 128). Even stages: a -> b; odd stages: b -> a.
    for (var s = 0u; s < 7u; s += 1u) {
        let half_m = 1u << s;
        let m = half_m << 1u;
        let block = (tid >> (s + 1u)) * m;
        let offset = tid & (m - 1u);
        let is_upper = offset >= half_m;
        let k_tw = offset & (half_m - 1u);
        let idx0 = block + k_tw;
        let idx1 = idx0 + half_m;
        let angle = TAU * f32(k_tw) / f32(m);
        let tw = vec2(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            fft_h_b[tid] = fft_h_butterfly(fft_h_a[idx0], fft_h_a[idx1], tw, is_upper);
        } else {
            fft_h_a[tid] = fft_h_butterfly(fft_h_b[idx0], fft_h_b[idx1], tw, is_upper);
        }
        workgroupBarrier();
    }

    // After s = 6 (even), result resides in fft_h_b[tid].
    if valid {
        let dst = FFT_SCRATCH_ORIGIN + vec2<i32>(i32(cascade * FFT_N + tid), i32(nz));
        textureStore(cloud_aux, dst, fft_h_b[tid]);
    }
}
