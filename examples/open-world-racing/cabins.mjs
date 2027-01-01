// The driver's place in every garage car. Car space: +x = left (driver's) side, +y = up, +z = forward, metres.
// `handle` is the outer door handle, `floor` the height of the cabin floor, `lean` how far the back leans (radians).
// The door turns around `axis` at `hinge` by `open` radians. Door meshes come from split-doors.mjs.
// `wheel` is a point on the axis of the steering wheel, level with the hands, `tilt` how far the top leans forward (radians).
// `grip` is the angle of the hands above nine and three o'clock.
export const CABINS = {
  ferrari: { hinge: [0.86, 0.6, 0.69], axis: [0, 1, 0], open: -1.1, handle: [0.92, 0.77, -0.43], floor: 0.22, lean: 0.42, hips: [0.35, 0.31, -0.02], wheel: [0.349, 0.7935, 0.3836], wheelRadius: 0.18, tilt: 0.364, grip: 0.2 },
  aventador: { hinge: [0.84, 0.72, 0.78], axis: [1, 0, 0], open: 1.05, handle: [0.95, 0.72, -0.25], floor: 0.17, lean: 0.62, hips: [0.38, 0.25, 0.02], wheel: [0.38, 0.7395, 0.4167], wheelRadius: 0.18, tilt: 0.306, grip: 0.2 }, // Scissor door: it goes up
  porsche: { hinge: [0.79, 0.6, 0.69], axis: [0, 1, 0], open: -1.1, handle: [0.83, 0.73, -0.35], floor: 0.12, lean: 0.45, hips: [0.34, 0.33, -0.15], wheel: [0.30, 0.775, 0.307], wheelRadius: 0.176, tilt: 0.504, grip: 0.7 },
  bmwm4: { hinge: [0.86, 0.6, 0.72], axis: [0, 1, 0], open: -1.1, handle: [0.91, 0.84, -0.30], floor: 0.28, lean: 0.38, hips: [0.38, 0.41, -0.02], wheel: [0.375, 0.83, 0.32], wheelRadius: 0.18, tilt: 0.42, grip: 0.2 },
};
