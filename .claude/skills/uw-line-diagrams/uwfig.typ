// House style for underworld3 line diagrams (Typst + CeTZ).
// The same roles, weights, dash patterns and colours as uwfig.py, so a figure
// can be prototyped in matplotlib and redrawn here (or the reverse) without
// changing its look. Import from a figure with
//     #import "uwfig.typ": *
// and spread a role into a draw call:  line(a, b, ..styles.boundary)
//
// Versions: written against cetz 0.3.4 / Typst 0.13 (the versions the
// cetz-figures skill compiles with); check the marks syntax on a newer cetz.

#import "@preview/cetz:0.3.4"   // the helpers below draw with cetz.draw

// ---- themes: one source, two outputs
// A figure for a web page compiles twice:
//     typst compile NAME.typ NAME.svg                          (light)
//     typst compile --input theme=dark NAME.typ NAME-dark.svg  (blueprint)
// and the page shows NAME-dark only in dark mode. Only colours change between
// the themes; weights, dashes and arrow heads do not, so the grayscale rule
// holds in both. The blueprint ground is a washed-out blue rather than black,
// and the physical colours keep their hues, made pale enough to read on it.
// Articles and print use the light theme.
#let theme-name = sys.inputs.at("theme", default: "light")
#let themes = (
  light: (
    paper:      rgb("#ffffff"),
    ink:        rgb("#1f2a33"),
    mesh-grey:  rgb("#9aa3aa"),
    velocity:   rgb("#1b6f6a"),   // teal
    force:      rgb("#a1522a"),   // rust
    energy:     rgb("#6b3d8f"),   // plum
    tint-fluid: rgb("#eef3f6"),
    tint-solid: rgb("#e4e0da"),
  ),
  dark: (
    paper:      rgb("#2d5277"),   // blueprint blue
    ink:        rgb("#f1f5f9"),
    mesh-grey:  rgb("#8fa9c3"),
    velocity:   rgb("#8fe6e0"),   // pale cyan
    force:      rgb("#f6b98f"),   // warm peach
    energy:     rgb("#d4b5f5"),   // lilac
    tint-fluid: rgb("#38618a"),   // a little lighter than the ground
    tint-solid: rgb("#234466"),   // a little darker than the ground
  ),
)
#let T = themes.at(theme-name)

// ---- colour tokens (secondary channel: every role also has a weight and dash)
#let paper = T.paper             // the ground: set page(fill: paper)
#let ink = T.ink                 // walls, bodies, text, dimensions
#let mesh-grey = T.mesh-grey     // mesh edges
#let velocity = T.velocity       // motion: velocity vectors, inflow profiles, streamlines
#let force = T.force             // forces, pressure, tractions, applied stress
#let energy = T.energy           // heat, work, energy flux
#let tint-fluid = T.tint-fluid
#let tint-solid = T.tint-solid

// ---- line roles: three weights (1.2 / 0.8 / 0.5 pt at final column width)
#let styles = (
  boundary:   (stroke: (paint: ink, thickness: 1.2pt)),                          // walls, bodies
  interface:  (stroke: (paint: ink, thickness: 0.8pt)),                          // free surface
  streamline: (stroke: (paint: velocity, thickness: 0.5pt)),                     // flow lines
  hidden:     (stroke: (paint: ink, thickness: 0.8pt, dash: "dashed")),
  cvline:     (stroke: (paint: ink, thickness: 0.8pt, dash: (5pt, 2pt, 1pt, 2pt))), // control volume
  axis:       (stroke: (paint: ink, thickness: 0.5pt, dash: (8pt, 2pt, 1pt, 2pt))), // centre line
  mesh:       (stroke: (paint: mesh-grey, thickness: 0.25pt)),
  leader:     (stroke: (paint: ink, thickness: 0.5pt)),
  // ---- arrow classes: each physical quantity has its own head and weight
  vvec:       (stroke: (paint: velocity, thickness: 0.9pt, cap: "round"),
               mark: (end: "stealth", fill: velocity, scale: 0.7, stroke: (dash: none))),
  fvec:       (stroke: (paint: force, thickness: 1.3pt, cap: "round"),
               mark: (end: "stealth", fill: force, scale: 0.9, stroke: (dash: none))),
  evec:       (stroke: (paint: energy, thickness: 1.1pt, cap: "round"),
               mark: (end: "stealth", fill: energy, scale: 0.8, stroke: (dash: none))),
  dim:        (stroke: (paint: ink, thickness: 0.5pt),
               mark: (symbol: ">", fill: ink, scale: 0.5)),                         // both ends
)

// ---- 45 degree hatching for solids / cross-sections (needs modpattern)
// #import "@preview/modpattern:0.1.0": modpattern
// #let hatch = modpattern((3pt, 3pt),
//   std.line(start: (0%, 0%), end: (100%, 100%), stroke: (paint: ink, thickness: 0.4pt)))

// ---- a parabolic inflow profile outside a vertical edge, arrows following the flow
// side: "left" = inlet (profile to the left of x0, arrows into the domain)
//       "right" = outlet (profile to the right of x0, arrows out of the domain)
#let inflow-profile(x0, y0, y1, umax, side: "left", n: 9, scale: 1.0) = {
  let k = scale                  // bind before the import: cetz.draw exports its own `scale`
  import cetz.draw: *
  let h = y1 - y0
  let u(y) = 4 * umax * (y - y0) * (y1 - y) / (h * h) * k
  let sgn = if side == "left" { -1 } else { 1 }
  let pts = range(0, 41).map(i => { let y = y0 + h * i / 40; (x0 + sgn * u(y), y) })
  line(..pts, stroke: (paint: velocity, thickness: 0.9pt))
  for i in range(1, n + 1) {
    let y = y0 + h * i / (n + 1)
    if side == "left" { line((x0 - u(y), y), (x0, y), ..styles.vvec) }
    else { line((x0, y), (x0 + u(y), y), ..styles.vvec) }
  }
}

// ---- a direct label with a backing in the ground colour so it reads over mesh lines
#let label(pos, body, anchor: "center") = {
  let at = anchor                // bind before the import: cetz.draw exports its own `anchor`
  import cetz.draw: *
  content(pos, box(fill: paper.transparentize(15%), inset: 2pt, radius: 2pt, text(8pt, fill: ink, body)),
          anchor: at)
}
