import numpy as np

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

"""Demonstration"""
# maze = """
# |S-------|
# |        |
# | ------ |
# | |    | |
# |   ||   |
# | ------ |
# | |    | |
# | | -- | |
# |   || | |
# ------E---
# """[1:-1].split('\n')

"""
Counterexample
We can't just greedily follow the edge with the highest current at each step to get the shortest route
"""
maze = """
|S-----------|
|            |
| |          |
| |          |
| |          |
| |          |
| |          |
| E          |
--------------
"""[1:-1].split('\n')

"""
Construct maze using graph
"""

maze_size_x, maze_size_y = len(maze[0]), len(maze)

start_coords, end_coords = None, None
for ir, row in enumerate(maze):
    if 'S' in row:
        start_coords = (row.index('S'), ir)
    if 'E' in row:
        end_coords = (row.index('E'), ir)

num_coord_map = {}
coord_num_map = {}
num_num_map = {}
coord_con_map = {}

n = -1

edges = set()


def find_connections(x: int, y: int):
    """Traverse around a point to find connections to it recursively."""
    global n

    n += 1
    num_coord_map[n] = (x, y)
    coord_num_map[(x, y)] = n

    directions = (
        (-1, 0),
        (+1, 0),
        (0, -1),
        (0, +1)
    )

    conns = []

    """Find all connections to this node"""
    for di, (dx, dy) in enumerate(directions):
        nx, ny = x + dx, y + dy

        if nx < 0 or nx >= maze_size_x or ny < 0 or ny >= maze_size_y:
            continue

        if maze[ny][nx] in {' ', 'S', 'E'}:
            conns.append((nx, ny))

    coord_con_map[(x, y)] = conns

    """Explore rest of maze"""
    for cx, cy in conns:
        # Don't want infinite loop backs!
        if (cx, cy) in coord_num_map:
            continue

        find_connections(cx, cy)


# Traverse string maze
find_connections(*start_coords)

# We don't care about coordinates, just the node numbers
N = len(coord_num_map)

start_n = coord_num_map[start_coords]
end_n = coord_num_map[end_coords]

for coord, conns in coord_con_map.items():
    # Convert coordinate connections to node numbers
    num_num_map[coord_num_map[coord]] = [coord_num_map[c] for c in conns]

    for n, conns_n in num_num_map.items():
        for cn in conns_n:
            # Order edges so that we don't add it to the set twice
            edges.add((min(n, cn), max(n, cn)))


"""
Suppose we had 2 nodes, V_A and V_B. Then the current entering A is

(V_B - V_A) / R

Defining arbitrarily + to mean current entering and - current leaving

Now suppose we had a node with voltage V_0 and connections V_i (1 <= i <= n)
The current can be written as

I = (1/R)(Σ{i=1 to n} V_i - n V_0)
  = 0  [KCL]

for n being the number of connections

all of these are linear in V_i, so we can represent it as a matrix


      | -n1  1   0 |   | V1 |   | I1 |
(1/R) |  1  -n2  0 | * | V2 | = | I2 |
      |  1   1 -n3 |   | V3 |   | I3 |

A -1 represents the nodes being connected, a 0 means they aren't.
Multiplying out the matrices gives all those linear equations on the LHS

However, the system isn't currently solvable.

                                              | V1 + c |
- The matrix is singular since multiplying by | V2 + c | for any c gives the same currents!
                                              | V3 + c |
                                                            (no unique solutions)
- This is because we have the freedom to choose a reference (ground) node [where V=0]
    - Current passing through depends on the DIFFERENCE in voltages!
- Once we do, voltages become relative to the ground node and a unique solution exists
- We know the end node is our ground node

- The net current at any node apart from the start/end nodes is 0 [KCL]
- At start/end nodes, it is I/-I respectively

                                           |  I |
The current matrix may look something like |  0 |
                                           | -I |

The variable "I" can be any arbitrary value (here 1.0A is used). It does not matter.

- At the start node, there is some known voltage V. At the end node, there is 0 voltage
- We can remove the row and column corresponding to the end node
    - It doesn't affect the other equations, since we know V=0 at the end
    - This makes the matrix non-singular and invertible

- Now, we can solve for the voltages

GV = I
V = G^-1 I

The voltages will come out -ve, but it doesn't affect the physics whatsoever.

- Once we have all the voltages, we can find the currents through each edge through (V_B - V_A)/R


NOTE: This "nodal" method always implicitly satisfies KVL as well!
Suppose we have a loop with resistors R between the points

A--R--B
|     |
R     R
|     |
D--R--C

KVL states that the sum of the voltage changes around any loop is 0.

(R/R) * [(V_A - V_B) + (V_B - V_C) + (V_C - V_D) + (V_D - V_A)] = 0
"""

I0 = 1.0
R = 1.0

# Set up matrix
matrix = np.zeros((N, N))

for i in range(N):
    matrix[i][i] = -len(num_num_map[i])

    for conn in num_num_map[i]:
        matrix[i][conn] = 1

matrix = R * matrix

# Remove ground node (at end node, V=0)
matrix = np.delete(matrix, end_n, 0)
matrix = np.delete(matrix, end_n, 1)

# Find inverse
inverse = np.linalg.inv(matrix)

# Construct currents matrix (all 0 apart from start node and end node, which is removed)
currents = np.zeros((N, 1))
currents[start_n] = I0  # Amps
currents = np.delete(currents, end_n, 0)

# Find voltages at each node
voltages = np.linalg.matmul(inverse, currents)

"""Find currents across edges"""

# Fix indices
n_voltages = {}

for i in range(0, N):
    if i == end_n:
        n_voltages[i] = 0
        continue

    n_voltages[i] = voltages[i if i < end_n else i - 1][0]

# Find currents at each edge
edge_currents = {}
for edge in edges:
    e_max, e_min = edge
    # Current can't be negative for an edge (I think?)
    edge_currents[edge] = abs((n_voltages[e_max] - n_voltages[e_min]) / R)


"""Draw maze on matplotlib"""

lc = LineCollection(
    [(num_coord_map[edge[0]], num_coord_map[edge[1]]) for edge in edge_currents.keys()]
)
lc.set_array(tuple(edge_currents.values()))

fig, ax = plt.subplots()
line = ax.add_collection(lc)

# Plot dots at each node
for point, n in coord_num_map.items():
    color = 'bo'
    if point == start_coords:
        color = 'go'
    elif point == end_coords:
        color = 'ro'

    ax.plot(*point, color)

# Plot text showing current of each EDGE (not node)!
for edge in edge_currents.keys():
    p1 = num_coord_map[edge[0]]
    p2 = num_coord_map[edge[1]]
    mid_x = (p1[0] + p2[0]) / 2
    mid_y = (p1[1] + p2[1]) / 2
    ax.text(mid_x, mid_y, str(round(edge_currents[edge], 2)))

plt.colorbar(lc)

plt.show()
