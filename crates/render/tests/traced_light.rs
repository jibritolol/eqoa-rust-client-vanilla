//! Traced Light (`render::rt::Gi`, `rtgi`): the light that fills a scene
//! traced after the opaque half of each frame and read back by the next
//! frame's receivers. A floor seen from above, as `ray_tracing.rs`'s.
//!
//! - Sky Light: the floor at a box's foot darker than the open floor, which
//!   is as it was; at strength 0 the picture is Ray Tracing's alone.
//! - Bounce Light: a red wall in the sun reddens the floor beside it, not
//!   the floor far from it.
//! - Dark Places (`rt::Dark`): Painted Fill lights the floor under a roof
//!   with its painted light and leaves the open floor as Bounce Light has
//!   it; Torches Only takes the lamp past its reach there and changes
//!   nothing in the open by day; the shares see a roof, a box's foot, and
//!   the eye goes indoors under the roof.
//!
//! Traced Light is set for the process (`rt::set_gi`) before its device is
//! made, so it has a test binary of its own. Needs an adapter that traces
//! rays and gives a hit's vertices back; without one it says so and passes.

use glam::{Mat4, Vec3};
use render::rt::{Dark, Gi, GiMode};
use render::{Draw, Lights, Renderer, View};
use std::sync::Mutex;

const SIZE: u32 = 128;
const HALF: f32 = 20.0;

/// The tests one at a time: Traced Light is the process's.
static ONE: Mutex<()> = Mutex::new(());

fn layer(color: [u8; 4]) -> esf::Layer {
    esf::Layer { flags: 0, texture: 0, wrap: 1, blend: 0, color, uv_transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], lod_bias: 0.8, uv_rate: [0.0; 2], emissive: [0; 4] }
}

fn quad(c: [Vec3; 4], n: Vec3, l: esf::Layer) -> esf::Model {
    let front = (c[1] - c[0]).cross(c[2] - c[0]).dot(n) > 0.0;
    let indices = if front { vec![0, 1, 2, 0, 2, 3] } else { vec![0, 2, 1, 0, 3, 2] };
    esf::Model {
        pos: c.iter().map(|p| p.to_array()).collect(),
        uv: vec![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        normal: vec![n.to_array(); 4],
        color: vec![[0.0, 0.0, 0.0, 1.0]; 4],
        batches: vec![esf::Batch { material: 0, layers: vec![l], indices, lod: None }],
        ..Default::default()
    }
}

fn floor() -> esf::Model {
    let s = HALF;
    quad([Vec3::new(-s, 0.0, -s), Vec3::new(-s, 0.0, s), Vec3::new(s, 0.0, s), Vec3::new(s, 0.0, -s)], Vec3::Y, layer([255; 4]))
}

fn cube(c: Vec3, h: f32) -> esf::Model {
    let mut m = esf::Model::default();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let mut n = Vec3::ZERO;
            n[axis] = sign;
            let (u, v) = (Vec3::new(n.y.abs() + n.z.abs(), n.x.abs(), 0.0), Vec3::new(0.0, n.z.abs(), n.x.abs() + n.y.abs()));
            let corners = [c + (n - u - v) * h, c + (n - u + v) * h, c + (n + u + v) * h, c + (n + u - v) * h];
            let q = quad(corners, n, layer([255; 4]));
            let base = m.pos.len() as u32;
            indices.extend(q.batches[0].indices.iter().map(|i| i + base));
            m.pos.extend(q.pos);
            m.uv.extend(q.uv);
            m.normal.extend(q.normal);
            m.color.extend(q.color);
        }
    }
    m.batches = vec![esf::Batch { material: 0, layers: vec![layer([255; 4])], indices, lod: None }];
    m
}

/// The floor from above, the sun at 45° travelling +x (`sun` its colour),
/// the zone's ambient `ambient`.
fn view(sun: Vec3, ambient: f32) -> View {
    let proj = glam::camera::rh::proj::directx::perspective(90f32.to_radians(), 1.0, 0.3, 800.0);
    let eye = Vec3::new(0.0, HALF, 0.0);
    let v = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
    View { eye, sun, sun_dir: Vec3::new(1.0, -1.0, 0.0).normalize(), ambient: Vec3::splat(ambient), clear: Vec3::splat(0.6), lights: Some(Lights::default()), ..View::daylight(proj * v) }
}

fn pixel(x: f32, z: f32) -> usize {
    let px = (((x / HALF) * 0.5 + 0.5) * SIZE as f32) as u32;
    let py = (((z / HALF) * 0.5 + 0.5) * SIZE as f32) as u32;
    ((py * SIZE + px) * 4) as usize
}

/// A device that traces rays with Traced Light `gi` set, and a renderer
/// with Dynamic Lighting, Sun Shadows and Ray Tracing on.
fn setup(gi: Option<Gi>) -> Option<(wgpu::Device, wgpu::Queue, Renderer)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })) else {
        eprintln!("SKIP: no graphics adapter");
        return None;
    };
    if !render::rt::supported(&adapter) || !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN) {
        eprintln!("SKIP: {} does not trace rays with their hits' vertices", adapter.get_info().name);
        return None;
    }
    render::rt::set_wanted(true);
    render::rt::set_gi(gi);
    let (device, queue) = pollster::block_on(adapter.request_device(&render::packed::device_descriptor(&adapter))).unwrap();
    let mut r = Renderer::new(&device, &queue, render::TARGET_FORMAT);
    r.set_dynamic_lighting(&device, true);
    r.set_sun_shadows(&device, true);
    r.set_ray_tracing(&device, true);
    assert!(r.ray_tracing());
    assert_eq!(r.traced_light(), gi.is_some(), "Traced Light runs as set");
    Some((device, queue, r))
}

/// The scene drawn `frames` times (the light gathered over them), the last
/// picture.
fn frames(d: &wgpu::Device, q: &wgpu::Queue, r: &mut Renderer, view: &View, draws: &[Draw], frames: u32) -> Vec<u8> {
    let mut px = Vec::new();
    for _ in 0..frames {
        px = render::capture(d, q, r, SIZE, SIZE, view, draws, None);
    }
    px
}

fn sky(strength: f32) -> Gi {
    let mut g = Gi::with(GiMode::Sky);
    g.strength = strength;
    g
}

#[test]
fn sky_light_darkens_a_boxs_foot_and_not_the_open_floor() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let none = |_: i32| None;
    // the ambient alone (no sun): the painted light is all there is
    let v = view(Vec3::ZERO, 0.5);
    let picture = |gi: Option<Gi>| {
        let (d, q, mut r) = setup(gi)?;
        let f = r.upload(&d, &q, &floor(), &[Mat4::IDENTITY.to_cols_array_2d()], &none);
        let b = r.upload(&d, &q, &cube(Vec3::new(0.0, 1.0, 0.0), 1.0), &[Mat4::IDENTITY.to_cols_array_2d()], &none);
        Some(frames(&d, &q, &mut r, &v, &[Draw::Model(&f), Draw::Model(&b)], 24))
    };
    let Some(off) = picture(None) else { return };
    let Some(on) = picture(Some(sky(1.0))) else { return };
    let Some(zero) = picture(Some(sky(0.0))) else { return };
    let (foot, open) = (pixel(1.3, 0.0), pixel(-14.0, 12.0));
    eprintln!("off foot {} open {}; sky foot {} open {}; strength 0 foot {}", off[foot], off[open], on[foot], on[open], zero[foot]);
    // a half-size texel is 0.6 units here: the foot's few tenths of a unit
    // are not resolved, the darkening beside the box is
    assert!((on[foot] as f32) < off[foot] as f32 * 0.92, "the box's foot darker: {} against {}", on[foot], off[foot]);
    assert!(on[open].abs_diff(off[open]) <= 6, "the open floor as it was: {} against {}", on[open], off[open]);
    let worst = zero.iter().zip(&off).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
    assert!(worst <= 1, "strength 0: Ray Tracing's picture, off by {worst}");
}

#[test]
fn bounce_light_carries_a_red_walls_colour_to_the_floor_beside_it() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let none = |_: i32| None;
    let Some((d, q, mut r)) = setup(Some(Gi::with(GiMode::Bounce))) else { return };
    // a red wall at x 3 facing −x, toward the sun's side; a dim sun, so the
    // floor's light is in the middle of the tone curve, not its shoulder
    let wall = quad([Vec3::new(3.0, 0.0, -12.0), Vec3::new(3.0, 8.0, -12.0), Vec3::new(3.0, 8.0, 12.0), Vec3::new(3.0, 0.0, 12.0)], Vec3::NEG_X, layer([255, 40, 40, 255]));
    let f = r.upload(&d, &q, &floor(), &[Mat4::IDENTITY.to_cols_array_2d()], &none);
    let w = r.upload(&d, &q, &wall, &[Mat4::IDENTITY.to_cols_array_2d()], &none);
    let px = frames(&d, &q, &mut r, &view(Vec3::splat(0.45), 0.15), &[Draw::Model(&f), Draw::Model(&w)], 24);
    let red = |k: usize| px[k] as f32 - px[k + 1] as f32;
    let (near, far) = (pixel(2.2, 0.0), pixel(-16.0, 0.0));
    eprintln!("near {:?} far {:?}", &px[near..near + 3], &px[far..far + 3]);
    assert!(px[near + 1] > 20, "the floor lit: {:?}", &px[near..near + 3]);
    assert!(red(near) > red(far) + 4.0, "redder beside the wall: {} against {}", red(near), red(far));
}

/// A roof over the floor from x `x0` to `x1` at height `y`, just over the
/// eye (out of the picture, in the rays' way), reaching far on z (at ±60 a
/// grazing eighth of the rays up passed its sides to the sky).
fn roof(x0: f32, x1: f32, y: f32) -> esf::Model {
    let z = 400.0;
    quad([Vec3::new(x0, y, -z), Vec3::new(x0, y, z), Vec3::new(x1, y, z), Vec3::new(x1, y, -z)], Vec3::NEG_Y, layer([255; 4]))
}

/// The floor and `more` drawn with Traced Light `gi` in `v`, `n` frames.
fn scene(gi: Gi, v: &View, more: &[esf::Model], n: u32) -> Option<Vec<u8>> {
    let none = |_: i32| None;
    let (d, q, mut r) = setup(Some(gi))?;
    let mut models = vec![r.upload(&d, &q, &floor(), &[Mat4::IDENTITY.to_cols_array_2d()], &none)];
    for m in more {
        models.push(r.upload(&d, &q, m, &[Mat4::IDENTITY.to_cols_array_2d()], &none));
    }
    let draws: Vec<Draw> = models.iter().map(Draw::Model).collect();
    Some(frames(&d, &q, &mut r, v, &draws, n))
}

#[test]
fn painted_fill_lights_a_roofed_floor_and_leaves_the_open_one() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // no sun, the ambient: under the roof nothing but its bounce of the sky
    // lights the floor; the painted light (the ambient here) fills it
    let v = view(Vec3::ZERO, 0.5);
    let half = [roof(-400.0, 0.0, HALF + 1.0)];
    let Some(neither) = scene(Gi::with(GiMode::Bounce), &v, &half, 32) else { return };
    let Some(fill) = scene(Gi::with(GiMode::Bounce).dark(Dark::Fill), &v, &half, 32) else { return };
    let (under, open) = (pixel(-16.0, 0.0), pixel(14.0, 0.0));
    eprintln!("neither under {} open {}; fill under {} open {}", neither[under], neither[open], fill[under], fill[open]);
    assert!(fill[under] as f32 > neither[under] as f32 + 15.0, "the roofed floor filled: {} against {}", fill[under], neither[under]);
    assert!(fill[open].abs_diff(neither[open]) <= 4, "the open floor as Bounce Light has it: {} against {}", fill[open], neither[open]);
}

#[test]
fn torches_only_take_the_lamp_further_and_leave_the_day() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // a lamp in the middle of a roofed floor, its own reach 8
    let lamp = render::PointLight { at: Vec3::new(0.0, 3.0, 0.0), range: 8.0, color: Vec3::splat(0.6), fixed: false, key: 7 };
    let night = View { lights: Some(Lights::new(&[lamp])), ..view(Vec3::ZERO, 0.05) };
    let all = [roof(-400.0, 400.0, HALF + 1.0)];
    let torches = Gi::with(GiMode::Bounce).dark(Dark::Torches);
    let Some(neither) = scene(Gi::with(GiMode::Bounce), &night, &all, 32) else { return };
    let Some(lit) = scene(torches, &night, &all, 32) else { return };
    let (near, far) = (pixel(4.0, 0.0), pixel(12.0, 0.0));
    eprintln!("neither near {} far {}; torches near {} far {}", neither[near], neither[far], lit[near], lit[far]);
    assert!(lit[near] as f32 > neither[near] as f32 + 20.0, "brighter by the lamp: {} against {}", lit[near], neither[near]);
    assert!(lit[far] as f32 > neither[far] as f32 + 20.0, "past the lamp's own reach: {} against {}", lit[far], neither[far]);
    // by day in the open, the same lamp: as Bounce Light has it (the eye
    // outdoors, the lamp the game's)
    let day = View { lights: Some(Lights::new(&[lamp])), ..view(Vec3::splat(0.45), 0.15) };
    let Some(a) = scene(Gi::with(GiMode::Bounce), &day, &[], 32) else { return };
    let Some(b) = scene(torches, &day, &[], 32) else { return };
    let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
    assert!(worst <= 3, "the open day unchanged, off by {worst}");
}

#[test]
fn dark_places_shares_see_a_roof_and_a_boxs_foot_and_the_eye_goes_indoors() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let v = view(Vec3::ZERO, 0.5);
    // the debug view: red the share of rays that ran clear, green the sky
    // seen overhead, blue how far the eye is indoors
    let mut g = Gi::with(GiMode::Bounce).dark(Dark::Fill);
    g.debug = 3;
    let b = cube(Vec3::new(0.0, 1.0, 0.0), 1.0);
    let Some(open) = scene(g, &v, std::slice::from_ref(&b), 32) else { return };
    let Some(roofed) = scene(g, &v, &[b, roof(-400.0, 400.0, HALF + 1.0)], 32) else { return };
    let (foot, floor) = (pixel(1.3, 0.0), pixel(-14.0, 12.0));
    let at = |px: &[u8], k: usize| [px[k], px[k + 1], px[k + 2]];
    eprintln!("open: floor {:?} foot {:?}; roofed: floor {:?}", at(&open, floor), at(&open, foot), at(&roofed, floor));
    let (o, r) = (at(&open, floor), at(&roofed, floor));
    assert!(o[0] > 230 && o[1] > 230 && o[2] < 25, "the open floor clear, under the sky, the eye outdoors: {o:?}");
    assert!(r[1] < 25 && r[2] > 230, "under the roof no sky, the eye indoors: {r:?}");
    assert!((open[foot] as f32) < o[0] as f32 - 30.0, "a box's foot less clear: {} against {}", open[foot], o[0]);
}
