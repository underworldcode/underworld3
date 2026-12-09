---
slides:
  title: Underworld3 quickstart, with AI
---

<!-- .slide: class="title-slide" -->

# Underworld3 quickstart, with AI

<p class="subtitle">From prompts to mantle flow</p>

Louis Moresi (The Australian National University) and Stuart Clark (University of New South Wales)

<p class="aside">Press <b>S</b> for speaker notes</p>

Note:
The demo follows Stuart Clark's work "From prompts to mantle flow,
building an Underworld3 model with GPT-6", which is being prepared as an
Underworld Technical Note; the figures are his. It replaces a separate talk
on installation: installing is now one command (or none, on Binder), and the
interesting question is what you do next.

<--o-->

## Zero install: run it on Binder

<div class="cols">
<div style="flex: 1.9">

<img class="fig shot" src="figures/binder-notebook.png" alt="JupyterLab on mybinder.org with the Underworld3 tutorials: the file browser lists notebooks 1 to 17, and notebook 8, Rayleigh-Bénard convection, is open, showing its equations, an annulus temperature field and the first code cells.">

</div>
<div class="smaller">

<a href="https://mybinder.org/v2/gh/underworldcode/uw3-binder-launcher/development?labpath=docs%2Fbeginner%2Ftutorials%2FNotebook_Index.ipynb"><img src="https://mybinder.org/badge_logo.svg" alt="Launch on Binder" style="height: 48px; border: 0; box-shadow: none; margin: 0"></a>

The tutorials, in JupyterLab in your browser, with the **development**
version of Underworld3. Nothing to install.

The **launcher** runs any public notebook repository with Underworld3:
a course, or a paper's examples, with one link.

[uw3-binder-launcher](https://github.com/underworldcode/uw3-binder-launcher)

</div>
</div>

<p class="aside">mybinder.org is free and shared: a session takes a minute or two to start, is small, and is deleted when you leave.</p>

Note:
Binder starts a container with Underworld3 already built and opens the
tutorials. The launcher repository pins the Underworld3 version (here the
development branch) and can pull any public GitHub repository of notebooks
into the session with nbgitpuller, so a course or a paper's examples can be
run with one link. Binder is for trying things: sessions are small, time out
when idle and keep nothing.

<--o-->

## Installing takes five minutes

Use the **development** branch for now: it moves quickly, and the
documentation follows it.

```bash
git clone -b development https://github.com/underworldcode/underworld3
cd underworld3
./uw setup
```

The setup wizard

1. installs [pixi](https://pixi.sh/) if needed (a package manager)
2. asks two questions to configure the environment
3. installs the dependencies and builds Underworld3

Then `./uw jupyter lab` starts a notebook server in that environment.

<p class="aside">underworld3.readthedocs.io → Installation</p>

Note:
The two questions are whether to build the adaptive-meshing (AMR) tools and
which environment to install (the runtime one has visualisation and Jupyter).
Everything is pinned, so a fresh install gives the same versions as everyone
else's. To update later: git pull, then ./uw setup again rebuilds. Stuart used
this route (with the v3.2.0 release): No AMR, Runtime, and the platform's
default MPI.

<--o-->

## The documentation

<div class="shotpair">
<img class="fig shot" src="figures/docs-usage-multigrid.png" alt="The usage guide Multigrid Preconditioning: FMG vs GAMG, explaining the two multigrid flavours and showing that building a mesh with refinement=2 is enough for Stokes to use geometric multigrid.">
<img class="fig shot" src="figures/docs-api-advdiff.png" alt="The API reference for SNES_AdvectionDiffusion: the advection-diffusion equation with its time-derivative, flux and source terms marked, a description of the semi-Lagrangian method, and the list of parameters.">
<p class="caption"><b>Usage guides</b> explain how and why: here,
choosing a multigrid preconditioner</p>
<p class="caption"><b>API reference</b>: every class, with the equation it
solves and its parameters</p>
</div>

<p class="aside">underworld3.readthedocs.io: Getting started (the tutorials),
Advanced usage, API reference, Developer documentation</p>

Note:
Two kinds of page. The usage guides are written for a task: what the
options are, which to choose and why, with a short working example; the
multigrid page shows that one argument, refinement=2 on the mesh, is all a
Stokes solve needs to use geometric multigrid. The API reference is built
from the docstrings: each solver states the equation it solves in the
template form (time derivative, flux, source), then its parameters. The
"latest" version on ReadTheDocs follows the development branch. An AI
assistant reads the same pages and the same tutorials, so they are also what
it learns from.

<--o-->

## Driving the model with an AI assistant

<div class="cols smaller">
<div>

Stuart's setup:

- GPT-6 Luna in the Codex desktop environment
- Ubuntu 26.04 in a virtual machine, 24 CPUs, 30&nbsp;GiB
- Underworld3 v3.2.0, installed with `./uw setup`
- one notebook, run on one MPI rank

</div>
<div>

The workflow:

1. **prompt**: describe the model in words
2. **run**: the assistant writes and executes a notebook
3. **inspect**: read the tables and figures it produces
4. **refine**: say what is wrong, and repeat

</div>
</div>

Install Underworld3 **locally** first: the assistant works on your
machine, not on Binder. The Claude Code CLI installs with
`./uw install-claude`; other assistants are installed separately, for now.

An Underworld3 **MCP server**, so that an assistant can ask a run what
happened (its steps, solves and problems) instead of reading files, is a
work in progress.

<p class="moral"><b>Review everything.</b> Generated code can be incomplete
or wrong; run it in a controlled environment and check it before you use it.</p>

Note:
The assistant installs the software, writes the notebook, runs it and
reports. The human's job is the third step: reading what came back and
deciding whether it is the model they meant. Stuart's note carries a careful
disclaimer to this effect, which is the right attitude: the assistant is a
fast, literal collaborator, not a referee.

The assistant needs a local installation to run the notebooks it writes;
Binder sessions are for trying the tutorials. The setup wizard's Developer
option brings nodejs into the environment and offers to install the Claude
Code CLI (or later: ./uw install-claude, then ./uw claude). Codex, which
Stuart used, and other assistants have to be installed by hand for now.

<--o-->

## The conversation, in five prompts

<div class="smaller">

| Prompt | What it changed |
|---|---|
| "Build a notebook that installs and runs Underworld3 … an annulus mantle convection model with surface velocities in four parts …" | The whole model as one request, but the temperature was not carried by the flow |
| "… in reality we need to … advect the temperatures." | A coupled flow and advection–diffusion run |
| "The velocities vary across the surface smoothly. Rather they should have discrete velocities …" | Plate-like sectors instead of a smooth curve |
| "… 2 cm/yr anticlockwise, 2 cm/yr clockwise, 8 cm/yr anticlockwise, 8 cm/yr clockwise. Also, the plots should display as continuous …" | Four speeds in one model; smooth display |
| "I would like a single prompt that would create the final output …" | A copy-ready prompt that rebuilds everything |

</div>

<p class="aside">Prompt excerpts, lightly edited for readability.</p>

Note:
Each prompt after the first corrects a misreading: the assistant took the
initial description literally, and the human saw from the output what had
been understood. This is the useful pattern: inspect the result, then say
precisely what is wrong. The last prompt turns the conversation into one
reproducible request, which can be run again on a clean machine.

<--o-->

## The model it built

<img class="fig" src="https://raw.githubusercontent.com/StuartRClark/Underworld3_withChatGPT/main/annulus_convection_figures/temperature_velocity_30Ma.png" style="width: 860px" alt="Two annulus maps at 30 Ma: temperature, hot at the core-mantle boundary and cold at the surface, and velocity magnitude, small in the mantle with bright spots at the surface where the plate sectors meet.">

<div class="cols smaller">
<div>

- 2-D annulus, 3480 to 6371 km radius
- four 90° surface sectors: +2, −2, +8, −8 cm/yr
- Ra $= 10^4$; 30 Ma in 60 steps on a coarse mesh

</div>
<div>

- geotherm: 0, 1300, 1600, 3000 °C at 0, 100, 660, 2891 km
- viscosity $10^{22}$ / $10^{19}$ / $10^{21}$ Pa s in lithosphere, asthenosphere, lower mantle

</div>
</div>

<p class="aside">Temperature and velocity magnitude at 30 Ma. Figure: S. Clark.</p>

Note:
The notebook tabulates every parameter, the equations, the initial and final
states, and the velocity jumps implied by the sector speeds at each
junction. All of it came from the prompts; none of it was written by hand.

<--o-->

## Reading the result

The assistant built what it was asked for. Checking it is still our job:

- **The 32.6 cm/yr peak speed** is the singularity where two plate sectors
  meet, not mantle flow; the imposed speeds peak at 8 cm/yr.
- **The temperature ripples** come from the coarse mesh.
- **An SVD coarse solve** was copied from our own v3.2.0 tutorials; it has
  since been removed from the examples.

<p class="moral"><b>Prompt, run, inspect, refine.</b> Each of these is a
prompt for the next round.</p>

Note:
These are teaching points, not criticisms of the exercise: they are exactly
what the inspect step is for. The assistant builds what the prompt asks for,
so the physics has to be right in the prompt. A user who reads the velocity
map asks why the fastest flow sits at four points on the surface; a user who
refines the mesh sees the ripples go. The
last one is ours: the assistant learned it from the tutorials, which is a
good reason to keep the examples clean.

<--o-->

## Try it

Stuart's copy-ready prompt (abridged):

> Create an annotated, executable notebook named
> `annulus_mantle_convection.ipynb` and run all of its cells. Use
> Underworld3's native APIs; do not substitute a toy solver or pseudocode.
> … Build one two-dimensional annulus mantle model with … Label the model as
> a coarse test example, not a validated or converged mantle-convection
> benchmark.

- the full prompt, the executed notebook and the figures will be published
  with the technical note
- without an assistant: install, `./uw jupyter lab`, and run the notebook

Note:
The prompt describes the machine, the installation route, the model, and
what to report, including the warning not to oversell the result. It is
being rerun against the current development version of Underworld3.
