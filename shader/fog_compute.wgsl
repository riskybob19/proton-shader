fn compute(input: ComputeInput) {
    let size = textureDimensions(reflection_history);
    let cell = vec2<i32>(input.cell.xy);
    let local_xy = vec2<i32>(i32(input.local & 7u), i32(input.local >> 3u));
    let in_bounds = input.in_bounds && all(input.cell.xy < size);
    resolve_reflection_workgroup(cell, local_xy, in_bounds);
}
