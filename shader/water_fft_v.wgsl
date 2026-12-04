// Pass 2 of 2D GPU IFFT Ocean Solver (Vertical 128-point Radix-2 DIT IFFT in SMEM):
// Reads intermediate horizontal FFT rows from cloud_aux [384..768, 256..384), completes
// the 2D IFFT for all 3 JONSWAP + TMA cascades, and stores spatial (height, convergence,
// slope_x, slope_z) into water_ocean [0..384, 0..128).

var<workgroup> fft_v_a: array<vec4<f32>, 128>;
var<workgroup> fft_v_b: array<vec4<f32>, 128>;

fn fft_v_butterfly(a: vec4<f32>, b: vec4<f32>, tw: vec2<f32>, is_upper: bool) -> vec4<f32> {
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
    let col = input.cell.x;
    let valid = col < 384u;

    let rev = reverseBits(tid) >> 25u;
    var init_val = vec4(0.0);
    if valid {
        let src = FFT_SCRATCH_ORIGIN + vec2<i32>(i32(col), i32(tid));
        init_val = textureLoad(cloud_aux, src, 0);
    }
    fft_v_a[rev] = init_val;
    workgroupBarrier();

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
            fft_v_b[tid] = fft_v_butterfly(fft_v_a[idx0], fft_v_a[idx1], tw, is_upper);
        } else {
            fft_v_a[tid] = fft_v_butterfly(fft_v_b[idx0], fft_v_b[idx1], tw, is_upper);
        }
        workgroupBarrier();
    }

    // Store final real spatial fields: (height, jacobian_convergence, slope_x, slope_z).
    if valid {
        let dst = vec2<i32>(i32(col), i32(tid));
        let out_val = clamp(fft_v_b[tid], vec4(-8.0), vec4(8.0));
        textureStore(water_ocean, dst, out_val);
    }
}
