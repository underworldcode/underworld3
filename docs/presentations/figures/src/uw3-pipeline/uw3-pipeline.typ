// How Underworld3 turns a problem statement into a solution
// (presentations: underworld3-fe-code). The equations are SymPy expressions;
// the mesh comes from gmsh (or a file) with named boundaries; SymPy writes C
// pointwise functions for the residual and the Jacobian, which are compiled
// and handed to PETSc. PETSc's DMPlex assembles over elements and quadrature
// points, SNES runs Newton's method and KSP/PC solve the linear systems.
// Double column (183 mm). Uses the house tokens in uwfig.typ.
//
// Build (from the repository root):
//   typst compile --root . docs/presentations/figures/src/uw3-pipeline/uw3-pipeline.typ \
//       docs/presentations/figures/uw3-pipeline.svg

#import "/.claude/skills/uw-line-diagrams/uwfig.typ": *
#set page(width: auto, height: auto, margin: 1mm, fill: paper)
#set text(font: ("Helvetica", "Arial"), size: 8pt, fill: ink)

#cetz.canvas(length: 1mm, {
  import cetz.draw: *

  let (w, h) = (40, 24)
  let box-at(x, y, title, body, fill: tint-fluid) = {
    rect((x, y), (x + w, y + h), fill: fill, ..styles.boundary)
    content((x + w / 2, y + h - 4), text(9pt, weight: "bold", title))
    content((x + w / 2, y + h / 2 - 3), align(center, text(7.5pt, body)))
  }
  let arrow(a, b) = line(a, b, ..styles.leader, mark: (end: "stealth", fill: ink, scale: 0.6))

  // top row: the problem statement, code generation, PETSc
  box-at(0, 30, [Equations], [SymPy expressions: \ flux $bold(F)$, source $f$, \ constitutive model])
  box-at(55, 30, [Code generation], [SymPy writes C for \ residual and Jacobian; \ compiled and cached])
  box-at(110, 30, [PETSc], [DMPlex assembles; \ SNES: Newton; \ KSP / PC: linear solves], fill: tint-solid)
  // bottom row: the mesh, the solution
  box-at(55, 0, [Mesh], [gmsh or a mesh file; \ named boundaries; \ boundary conditions])
  box-at(110, 0, [Solution], [mesh variables: \ nodal values $bold(d)$ \ for the next step])

  arrow((w + 1, 42), (54, 42))
  arrow((55 + w + 1, 42), (109, 42))
  arrow((55 + w + 1, 14), (112, 29))
  arrow((130, 29), (130, 25))
})
