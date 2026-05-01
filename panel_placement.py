# Task 2: Smart Panel Placement
# Input: 2D grid where 1 = obstacle, 0 = open space
# Output: Top 5 best positions to place solar panels

import numpy as np

# Define the Roof Grid

# The grid represents a rooftop viewed from above
# 0 = open space (can place panel here)
# 1 = obstacle (cannot place panel here, e.g., chimney, vent)
# We use a 5x5 grid for better demonstration

grid = [
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
]

# Scoring Logic

def score_cell(grid, i, j):
    """
    Calculate how good position (i, j) is for a solar panel.

    Rules:
    - If the cell is an obstacle (1), return -1 (invalid)
    - Start with score = 10 (base score for any open cell)
    - Subtract 2 if on the top or left edge (edges get less sun / structurally weak)
    - Subtract 3 for each obstacle in the surrounding 8 cells
      (nearby obstacles block sunlight and reduce usable area)
    """
    if grid[i][j] == 1:
        return -1  # can't place panel on obstacle

    score = 10  # every open cell starts with score 10

    # Edge penalty: top row (i==0) or left column (j==0)
    if i == 0 or j == 0:
        score -= 2

    # Also penalise bottom and right edges
    if i == len(grid) - 1 or j == len(grid[0]) - 1:
        score -= 2

    # Check all 8 surrounding neighbours (i-1 to i+1, j-1 to j+1)
    # max(0, i-1) ensures we don't go below row 0
    # min(len(grid), i+2) ensures we don't go above the last row
    for x in range(max(0, i - 1), min(len(grid), i + 2)):
        for y in range(max(0, j - 1), min(len(grid[0]), j + 2)):
            if grid[x][y] == 1:
                score -= 3  # nearby obstacle → worse position

    return score

# STEP 3: Find Top 5 Best Positions

def best_positions(grid):
    """
    Loop through every cell in the grid.
    Score it using score_cell().
    Return the top 5 highest-scoring valid positions.
    """
    scores = []  # will store ((row, col), score) pairs

    for i in range(len(grid)):           # loop over every row
        for j in range(len(grid[0])):    # loop over every column
            s = score_cell(grid, i, j)
            if s > 0:                    # only keep valid (non-obstacle) positions
                scores.append(((i, j), s))

    # Sort by score, highest first (reverse=True)
    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:5]  # return only top 5

# Print Results

top5 = best_positions(grid)

print("Top 5 Solar Panel Positions:")
print(f"{'Rank':<6} {'Position':<12} {'Score'}")
for rank, ((i, j), s) in enumerate(top5, start=1):
    print(f"{rank:<6} Row={i}, Col={j}   Score={s}")

# Visual map of the grid
print("\nGrid Map (P1-P5 = recommended positions, XX = obstacle):")
display = [['  .' if cell == 0 else ' XX' for cell in row] for row in grid]
for rank, ((i, j), s) in enumerate(top5, start=1):
    display[i][j] = f' P{rank}'
for row in display:
    print(''.join(row))

# STEP 5: Edge Case Handling

def check_edge_cases(grid):
    total    = len(grid) * len(grid[0])
    obstacles = sum(cell for row in grid for cell in row)  # count all 1s
    usable   = total - obstacles
    pct      = usable / total * 100

    print(f"\nEdge Case Check:")
    print(f"  Total cells : {total}")
    print(f"  Obstacles   : {obstacles}")
    print(f"  Usable cells: {usable} ({pct:.0f}%)")

    if usable == 0:
        print("  ERROR: Roof is completely blocked. Cannot place any panels.")
    elif pct < 30:
        print("  WARNING: Very few open spots. Consider smaller panels.")
    else:
        print("  OK: Roof has enough space for panels.")

check_edge_cases(grid)
def best_positions_low_sunlight(grid):
    """
    In low-sunlight regions (e.g., cloudy/northern climates),
    we give extra score to cells in the upper rows of the grid
    because they represent the south-facing part of the roof
    (in the northern hemisphere, south-facing panels get more sun).
    """
    scores = []
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            s = score_cell(grid, i, j)
            if s > 0:
                # South-facing bonus: lower row index = closer to top = more south-facing
                south_bonus = (len(grid) - i) * 0.5
                scores.append(((i, j), round(s + south_bonus, 1)))
 
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:5]
print("\nTop 5 positions (adjusted for low-sunlight region):")
for rank, ((i, j), s) in enumerate(best_positions_low_sunlight(grid), start=1):
    print(f"  Rank {rank}: Row={i}, Col={j}, Adjusted Score={s}")

    """
Limitations:
- Grid is a simple 0/1 map; real roofs have irregular shapes
- Shadow direction and sun angle not considered
- All open cells treated equally (no actual irradiance data per cell)
 
Improvements:
- Use satellite irradiance maps per cell (e.g., PVGIS API)
- Model shadow direction based on time of day
- Support variable panel sizes (1x2, 2x3 cells)
"""