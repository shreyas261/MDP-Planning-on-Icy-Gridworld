import sys


orientations = ['^','>','<','v']
combinations = ["nk_ng","k_ng"]
pi = {}
v = {}
id_map = {}

def get_door(grid):
    n = len(grid)
    m = len(grid[0])
    doory = -1
    doorx = -1
    for x in range(n):
        for y in range(m):
            if grid[x][y] == 'd':
                doorx = x
                doory = y
            if grid[x][y] == 's':
                grid[x][y] = '_'
                    
    return doorx,doory,grid

def init_states(grid):
    n = len(grid)
    m = len(grid[0])
    id = 0
    goal = -1
    for x in range(n):
        for y in range(m):
            if grid[x][y] != 'W':
                for face in orientations:
                    if grid[x][y] == 'g':
                        id_map[str(x) + "_" + str(y) + "_" + face + "_" + "k_g"] = id
                        goal = id
                        id+=1
                    else :
                        for comb in combinations:
                            id_map[str(x) + "_" + str(y) + "_" + face + "_" + comb] = id
                            id+=1
    return goal

def init_grid(path):
    grid = []
    lines = open(path,'r')
    for line in lines:
        grid.append(line.split())
    return grid

def get_test(path):
    lines = open(path,'r')
    grids = []
    grid  = []
    gridworldpath = ""
    for line in lines:
        if line == "Testcase\n":
            grids.append(grid)
            grid = []

        else:
            grid.append(line.split())
    grids.append(grid)
    gridworldpath = grids[0][0][3]
    grids = grids[1:]
    return grids,gridworldpath

def value_policy(path):
    lines = open(path,'r')
    state = 0
    for line in lines:
        v_p = line.split()
        pi[state] = v_p[1]
        v[state] = v_p[0]
        state += 1


def optimal(grids):

    for grid in grids:
        n = len(grid)
        m = len(grid[0])
        k = "k"
        g = "g"
        agent = None
        for x in range(n):
            for y in range(m):
                if(grid[x][y] == "k"):
                    k = "nk"
                elif(grid[x][y] in orientations):
                    agent = str(x) + "_" + str(y) + "_" + grid[x][y]
                elif(grid[x][y] == 'g'):
                    g = "ng"

        agent += "_" + k + "_" + g
        print(pi[id_map[agent]])



args = sys.argv
grids,gridworldpath = get_test(args[6])
value_policy(args[4])
world = init_grid(gridworldpath)
doorx,doory,world = get_door(world)
goal = init_states(world)
optimal(grids)

