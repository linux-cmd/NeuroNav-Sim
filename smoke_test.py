import os
from unittest.mock import patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame
from app import NeuroNavSim, Level, FREE, OCCUPIED, UNKNOWN, astar, distance

def main():
    sealed = np.array([[FREE, OCCUPIED], [OCCUPIED, FREE]])
    assert astar(sealed, (0, 0), (1, 1)) == [], "A* cut a blocked diagonal"
    risk_grid = np.array([[FREE, UNKNOWN, FREE], [FREE, FREE, FREE]])
    known_path = astar(risk_grid, (0, 0), (0, 2), allow_unknown=False)
    assert known_path and all(risk_grid[c] == FREE for c in known_path)
    sim = NeuroNavSim()
    try:
        with patch("pygame.time.get_ticks", return_value=1000):
            sim.update(1/60)
        sim.draw()
        assert sim.path and np.any(sim.grid == OCCUPIED) and np.any(sim.grid == FREE)
        assert sim.detections and not sim.robot_hits_obstacle(sim.robot_pos)
        sim.load_level(3)
        assert sim.current_level.name == "Problem Solver"
        sim.levels = [Level("Synthetic short run", (90.0, 90.0), (157.0, 90.0), ((215, 70, 30, 90),))]
        sim.load_level(0)
        for tick in range(1, 75):
            with patch("pygame.time.get_ticks", return_value=tick * 34):
                sim.update(1/30)
            assert not sim.robot_hits_obstacle(sim.robot_pos)
            if sim.goal_reached:
                break
        assert sim.goal_reached and distance(sim.robot_pos, sim.goal) < 18
        assert sim.status == "Goal reached", sim.status
        with patch("pygame.time.get_ticks", return_value=4000):
            sim.update(1/30)
        assert sim.status == "Goal reached", sim.status
        assert not sim.path and not sim.path_world and not sim.exploring
        sim.plan_path()
        assert sim.status == "Goal reached" and not sim.path
        sim.draw()
        print("PASS: A* corner/known cells, Training Course camera/map/route/render, level switch, short synthetic run and stable goal status")
    finally:
        pygame.quit()

if __name__ == "__main__":
    main()
