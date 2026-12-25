# NeuroNav-Sim

A Python desktop simulator that lets a 2D robot explore a maze, build an occupancy map, and plan a route to a goal. It runs without a physical robot, ROS, a GPU, or downloaded models.

![Training Course simulation: robot, synthetic camera and occupancy map](docs/simulation.webp)

[Project showcase](docs/index.html) · [Devpost](https://devpost.com/software/neuronav-sim) · [MIT license](LICENSE)

## Run locally

Tested on Windows with Python 3.13.2. From the repository root, create a virtual environment and install the tested dependency versions:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

On macOS or Linux the virtual environment interpreter is `.venv/bin/python`. A desktop display is needed for the interactive app; the smoke test does not open a window.

In the Training Course, watch the blue robot and its first frontier target. Click a clear part of the world to move the goal, or use **Space** to replan, **G** for a random goal, **N/P** or **1–4** to switch levels, **R** to reset, and **Esc** to quit.

## What the simulation demonstrates

The simulator draws a synthetic camera view and uses OpenCV color segmentation to detect simulated red obstacles. A simulated range scan and the detections update an occupancy grid. A* searches mapped free space, or the robot moves toward a frontier to map more of the maze. The display shows the robot, planned route, camera view, and map side by side.

These are simulation heuristics, not a trained AI model or a measured physical robotics result. Camera obstacle colors are fixed, range scans use the synthetic maze, and no claim is made that every goal or maze is always solvable.

## Reproduce the smoke test

```powershell
.\.venv\Scripts\python smoke_test.py
```

The test exercises A* corner/unknown handling, one Training Course camera/map/render frame, level selection, and collision-free arrival in a short synthetic course. It checks that a later planning tick leaves “Goal reached” intact. Passing is not a benchmark or physical validation.
