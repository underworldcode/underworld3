---
title: "Underworld3 Developer Documentation"
subtitle: "Complete Guide to Architecture, Implementation, and Development"
---

# Developer Documentation

This comprehensive documentation provides everything you need to understand, contribute to, and extend the Underworld3 computational geodynamics framework.

## What is Underworld3?

Underworld3 is a Python library for computational geodynamics and geophysical modeling, built on a foundation of:

- **PETSc parallel computing** for scalable finite element methods
- **SymPy symbolic mathematics** for mathematical self-description  
- **Particle-in-cell methods** for Lagrangian tracking
- **Natural mathematical syntax** for intuitive model development

## Getting Started

```{tip} Quick Navigation for Developers
- **New to UW3?** → Start with [Development Setup](guides/development-setup.md)
- **Working with math expressions?** → See [Mathematical Objects](UW3_Developers_MathematicalObjects.md)
- **Handling data arrays?** → Check [NDArray System](UW3_Developers_NDArrays.md)
- **Need coding standards?** → Reference [Style Guide](UW3_Style_and_Patterns_Guide.md)
```

## Documentation Authority Map

One governing document per topic (this records the [UW3 Style Charter](UW3_STYLE_CHARTER.md)
§10 authority map — the Charter itself wins on any conflict). Other documents on the
same topic are reference or historical material subordinate to the governing document.

| Topic | Governing document |
|-------|--------------------|
| Coding style & API conventions | [UW3 Style Charter](UW3_STYLE_CHARTER.md) (detailed reference: [Style Guide](UW3_Style_and_Patterns_Guide.md)) |
| Data access | [subsystems/data-access.md](subsystems/data-access.md) (internals reference: [NDArray System](UW3_Developers_NDArrays.md)) |
| Local scattered-point interpolation | [subsystems/interpolation.md](subsystems/interpolation.md) |
| Rotated free-slip & wall-normal datum | [subsystems/rotated-freeslip.md](subsystems/rotated-freeslip.md) |
| Thin sheet (plane stress, sphere, faults) | [subsystems/thin-sheet.md](subsystems/thin-sheet.md) |
| Fault multigrid (split-level hierarchy, parallel pairing) | [subsystems/fault-split-multigrid.md](subsystems/fault-split-multigrid.md) |
| Coupled fields & multipliers in the Stokes split | [subsystems/saddle-point-field-groups.md](subsystems/saddle-point-field-groups.md) (design: [design/micromorphic-plasticity.md](design/micromorphic-plasticity.md)) |
| Fault networks in parallel (placement, split, tail) | [design/fault-parallel-placement-2026-09.md](design/fault-parallel-placement-2026-09.md) (subsystem reference: [conforming-surfaces-and-fault-zones.md](subsystems/conforming-surfaces-and-fault-zones.md)) |
| The add-on's partition in parallel (one partition for the add-on hierarchy) | [design/parallel-addon-distribution-2026-10.md](design/parallel-addon-distribution-2026-10.md) |
| Analytic & benchmark solutions | [subsystems/analytic-solutions.md](subsystems/analytic-solutions.md) |
| Units | [design/UNITS_SIMPLIFIED_DESIGN_2025-11.md](design/UNITS_SIMPLIFIED_DESIGN_2025-11.md) |
| What a law reads from its solver (strain, strain rate) | [design/KINEMATIC_DECLARATIONS_2026-12.md](design/KINEMATIC_DECLARATIONS_2026-12.md) (proposed; the interim `_refuse_unknowns` hook) |
| Testing tiers | [TESTING-RELIABILITY-SYSTEM.md](TESTING-RELIABILITY-SYSTEM.md) |
| Branching & releases | [guides/branching-strategy.md](guides/branching-strategy.md) |
| Planning (GitHub Project, issues, discussions, wiki) | [guides/planning-on-github.md](guides/planning-on-github.md) |
| Docstring format | NumPy/Sphinx with RST `:math:` — Charter §6 and the [Style Guide docstring section](UW3_Style_and_Patterns_Guide.md) |
| Identity, geometric search & tolerances | [UW3 Style Charter](UW3_STYLE_CHARTER.md) §12 |
| Documentation file format | MyST Markdown (`.md`) for Sphinx — [Style Guide, Documentation Files](UW3_Style_and_Patterns_Guide.md#documentation-files) |

## Capability guides

Curated guidance that the code cannot state about itself: which scheme to
choose, which boundary treatment to prefer, how to make a hard solve
converge. Each is one page with front matter naming the families it applies
to, so `uw.capabilities()`, `uw.systems.Stokes.view()` and the MCP server list
it beside the family; the AI skills in `.claude/skills` are symlinks to these
pages, never copies. A change to a family is reviewed against its guides.

| Guide | Applies to |
|---|---|
| [Transport schemes](guides/transport-schemes.md) | advection-diffusion, Navier-Stokes, the history schemes |
| [Boundary-condition rulings](guides/boundary-condition-rulings.md) | every solver |
| [Nonlinear solver recipe](guides/nonlinear-solver.md) | viscoplastic Stokes |
| [Plasticity solvers](guides/plasticity-solvers.md) | viscoplastic and VEP Stokes |
| [Adaptive meshing](guides/adaptive-meshing.md) | moving-mesh convection |
| [Adapt-on-top faults](guides/adapt-on-top-faults.md) | fault models on adapted meshes |
| [Fault multigrid](guides/fault-multigrid.md) | the hierarchy and the strong patch for faulted Stokes |
| [Faults in convection](guides/faults-in-convection.md) | split-node faults in time-dependent Stokes |
| [Free-surface convection](guides/free-surface-convection.md) | free-surface Stokes |
| [Elasticity](guides/elasticity.md) | displacement-form solid mechanics and its laws |
| [Visualisation](guides/uw-visualisation.md), [CeTZ figures](guides/cetz-figures.md) | figures |
| [Line diagrams](guides/uw-line-diagrams.md) | drawn figures |

## Documentation Structure

This documentation is organized into focused sections:

- **Getting Started** — Development setup and contributing guidelines
- **Guides** — Practical how-to guides for scripts, notebooks, gmsh, code review
- **Architecture** — Mathematical objects and NDArray system internals
- **Design Documents** — Architecture decisions and design rationale
- **Subsystems** — Detailed documentation of each code module
- **Advanced Topics** — Solver development, MPI parallelism, PETSc integration

## Development Workflow

Underworld3 follows established patterns for maintaining code quality:

```
Feature Branch → Development → Testing → Documentation → Code Review → Integration
```

### Key Principles

1. **Solver Stability**: Preserve performance of validated numerical methods
2. **Backward Compatibility**: Smooth migration paths for API changes  
3. **Mathematical Clarity**: Code should look like mathematical equations
4. **Parallel Safety**: All operations designed for distributed computing
5. **Progressive Enhancement**: New features coexist with legacy patterns

## Quick Reference

### Common Development Tasks

| Task | Documentation | Quick Link |
|------|---------------|------------|
| Set up development environment | [Development Setup](guides/development-setup.md) | Environment configuration |
| Understand data access patterns | [NDArray System](UW3_Developers_NDArrays.md) | `var.array[...] = values` |
| Write mathematical expressions | [Mathematical Objects](UW3_Developers_MathematicalObjects.md) | `momentum = density * velocity` |
| Follow coding standards | [Style Guide](UW3_Style_and_Patterns_Guide.md) | Patterns and conventions |
| Add new functionality | [Contributing](guides/contributing.md) | Development workflow |
| Debug parallel issues | [MPI Parallelism](advanced/mpi-parallelism.md) | Parallel debugging |

### Build and Test Commands

```bash
# Build Underworld3 with pixi
pixi run underworld-build

# Run test suite
pixi run underworld-test

# Build documentation
pixi run docs-build
```

## Community and Support

- **Repository**: [github.com/underworldcode/underworld3](https://github.com/underworldcode/underworld3)
- **Issues**: Report bugs and request features on GitHub
- **Discussions**: Join the community for questions and collaboration
- **Documentation**: Help improve these docs through pull requests

---

```{note} About This Documentation
This developer documentation covers Underworld3 version 0.99+. It includes both conceptual guides and practical implementation details for contributing to the Underworld3 ecosystem.
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Getting Started

guides/development-setup
guides/contributing
UW3_STYLE_CHARTER
UW3_Style_and_Patterns_Guide
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Guides

guides/HOW-TO-WRITE-UW3-SCRIPTS
guides/notebook-style-guide
guides/GMSH_INTEGRATION_GUIDE
guides/CODE-REVIEW-PROCESS
guides/adversarial-review
guides/mcp-server
guides/style-gates
guides/SPELLING_CONVENTION
guides/version-management
guides/branching-strategy
guides/planning-on-github
guides/state-as-dataclass
guides/BINDER_CONTAINER_SETUP
guides/hpc-cluster-setup
guides/mpi-hang-supervision
guides/transport-schemes
guides/boundary-condition-rulings
guides/nonlinear-solver
guides/plasticity-solvers
guides/adaptive-meshing
guides/adapt-on-top-faults
guides/fault-multigrid
guides/faults-in-convection
guides/free-surface-convection
guides/elasticity
guides/uw-visualisation
guides/cetz-figures
guides/uw-line-diagrams
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Design Documents

design/run-plan-and-transcript
design/micromorphic-plasticity
design/UNITS_SIMPLIFIED_DESIGN_2025-11
design/ELASTIC_DISPLACEMENT_SOLVER_2026-12
design/KINEMATIC_DECLARATIONS_2026-12
design/ND_UNITS_BOUNDARY_CONTRACT
design/WHY_UNITS_NOT_DIMENSIONALITY
design/SYMBOL_DISAMBIGUATION_2025-12
design/ADAPTIVE_MESHING_DESIGN
design/mesh-adaptation-formulation
design/LAYER2_SBR_ADAPT_ON_TOP
design/NVB_GRADED_ADAPT
design/MULTIGRID_MINIMAL_CONTROL_2026-07
design/FAULT_MULTIGRID_HIERARCHIES
design/solver-wall-clock-guard
design/ARCHITECTURE_ANALYSIS
design/MATHEMATICAL_MIXIN_DESIGN
design/COORDINATE_MIGRATION_GUIDE
design/GEOGRAPHIC_COORDINATE_SYSTEM_DESIGN
design/mesh-geometry-audit
design/SWARM_MODERNIZATION_DESIGN_2026-07
design/PROJECTED_NORMALS_API_DESIGN
design/TURBULENCE_MODEL_DESIGN
design/declined-coord-units-proposal
design/nonlinear-solver-homotopy-warmstart
design/fault-zone-hybrid-architecture
design/eulerian-supg-transport
design/jit-shared-graph-codegen
design/fault-parallel-placement-2026-09
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Architecture

UW3_Developers_MathematicalObjects
UW3_Developers_NDArrays
TEMPLATE_EXPRESSION_PATTERN
TESTING-RELIABILITY-SYSTEM
CHANGELOG
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Subsystems

subsystems/meshing
subsystems/mesh-shape-relaxation
subsystems/conforming-surfaces-and-fault-zones
subsystems/discretisation
subsystems/integration-point-variables
subsystems/solvers
subsystems/boundary-stress-and-projection-postprocessing
subsystems/rotated-freeslip
subsystems/thin-sheet
subsystems/fault-split-multigrid
subsystems/saddle-point-field-groups
subsystems/petsc-jacobian-layout
subsystems/constitutive-models
subsystems/constitutive-models-theory
subsystems/constitutive-models-anisotropy
subsystems/stress-transport
subsystems/swarm-system
subsystems/data-access
subsystems/interpolation
subsystems/analytic-solutions
subsystems/expressions-functions
subsystems/containers
subsystems/checkpointing-system
subsystems/model-orchestration
subsystems/describe-and-view
subsystems/transcript-query
subsystems/jit-cache
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Advanced Topics

advanced/solver-development
advanced/mpi-parallelism
advanced/petsc-integration
```