import numpy as np
import sys

 
id_map = {}

orientations = ['^','>','<','v']
combinations = ["nk_ng","k_ng"]


orientation = {
    "^": {"forward": (-1, 0), "left": (0, -1), "right": (0, 1), "around": (1, 0)},
    "v": {"forward": (1, 0), "left": (0, 1), "right": (0, -1), "around": (-1, 0)},
    ">": {"forward": (0, 1), "left": (-1, 0), "right": (1, 0), "around": (0, -1)},
    "<": {"forward": (0, -1), "left": (1, 0), "right": (-1, 0), "around": (0, 1)}
}

direction = {
    "^" : {"left": "<", "right": ">", "forward": "^", "around": "v"},
    "v" : {"left": ">", "right": "<", "forward": "v", "around": "^"},
    ">" : {"left": "^", "right": "v", "forward": ">", "around": "<"},
    "<" : {"left": "v", "right": "^", "forward": "<", "around": ">"}
}

actions = {
    0 : "forward",
    1 : "left",
    2 : "right",
    3 : "around"
}

probabilities = {
    "forward": [0.5,0.3,0.2],
    "left"   : [0.9,0.1],
    "right"  : [0.9,0.1],
    "around" : [0.8,0.1,0.1]
}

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

def mdpPrinter(numStates,numActions,transition,reward,discount):
    print("numStates " +  str(numStates))
    print("numActions " + str(numActions))
    print("end -1")
    for state in range(numStates):
        for action in range(numActions):
            for state_s in range(numStates):
                if(transition[state][action][state_s] != 0):
                    print("transition " + str(state) +" " + str(action) +" "+str(state_s) + " " +str(reward[state][action][state_s]) + " " + str(transition[state][action][state_s]))
    print("mdpType episodic" )
    print("discount  " + str(discount))

                
def createMDP(path):
    grid = init_grid(path)
    doorx,doory,grid = get_door(grid)
    goal = init_states(grid)
    numStates = len(id_map)
    numActions = 4
    transition = np.zeros((numStates,numActions,numStates))
    reward = np.zeros((numStates,numActions,numStates))
    discount  = 0.9
    for id in id_map.keys():
        for action in range(numActions):
            val = id.split('_')
            x = int(val[0])
            y = int(val[1])
            o = val[2]
            n = len(grid)
            m = len(grid[0])
            p = probabilities[actions[action]]
            comb = val[3] + "_" + val[4]
            
            def is_valid(px, py):
                return 0 <= px < n and 0 <= py < m and grid[px][py] != 'W'

            if(action == 3):
                left = val[0] + "_" + val[1] + "_" + direction[o]["left"] + "_" + comb
                right = val[0] + "_" + val[1] + "_" + direction[o]["right"] + "_" + comb
                around = val[0] + "_" + val[1] + "_" + direction[o]["around"] + "_" + comb
                transition[id_map[id]][action][id_map[left]] = p[2]
                transition[id_map[id]][action][id_map[right]] = p[1]
                transition[id_map[id]][action][id_map[around]] = p[0]
                reward[id_map[id]][action][id_map[left]] = -1
                reward[id_map[id]][action][id_map[right]] = -1
                reward[id_map[id]][action][id_map[around]] = -1
            
            
            
            elif(action == 2):
                right = val[0] + "_" + val[1] + "_" + direction[o]["right"] + "_" + comb
                around = val[0] + "_" + val[1] + "_" + direction[o]["around"] + "_" + comb
                transition[id_map[id]][action][id_map[right]] = p[0]
                transition[id_map[id]][action][id_map[around]] = p[1]
                reward[id_map[id]][action][id_map[right]] = -1
                reward[id_map[id]][action][id_map[around]] = -1
            
            

            elif(action == 1):
                left = val[0] + "_" + val[1] + "_" + direction[o]["left"] + "_" + comb
                around = val[0] + "_" + val[1] + "_" + direction[o]["around"] + "_" + comb
                transition[id_map[id]][action][id_map[left]] = p[0]
                transition[id_map[id]][action][id_map[around]] = p[1]
                reward[id_map[id]][action][id_map[left]] = -1
                reward[id_map[id]][action][id_map[around]] = -1
            

            else:
                x1 = x + orientation[o][actions[action]][0]
                y1 = y + orientation[o][actions[action]][1]
                x2 = x + 2*orientation[o][actions[action]][0]
                y2 = y + 2*orientation[o][actions[action]][1]
                x3 = x + 3*orientation[o][actions[action]][0]
                y3 = y + 3*orientation[o][actions[action]][1]
                id1 = str(x1) + "_" + str(y1) + "_" + o + "_"
                id2 = str(x2) + "_" + str(y2) + "_" + o + "_"
                id3 = str(x3) + "_" + str(y3) + "_" + o + "_"
                
                if val[3] == "nk" and val[4] == "ng":
                    grid[doorx][doory] = 'W'

                    valid_x1 = is_valid(x1,y1)
                    valid_x2 = is_valid(x2,y2)
                    valid_x3 = is_valid(x3,y3)

                    if valid_x1 and valid_x2 and valid_x3:
                        v1 = grid[x1][y1]
                        v2 = grid[x2][y2]
                        v3 = grid[x3][y3]

                        if v1 == '_' and v2 == '_' and v3 == '_':
                            id1 += comb
                            id2 += comb
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1
            

                        elif v1 == '_' and v2 == '_' and v3 == 'k':
                            id1 += comb
                            id2 += comb
                            id3 += "k" + "_" + val[4]
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1

                        elif v1 == '_' and v2 == 'k' and v3 == '_':
                            id1 += comb
                            id2 += "k" + "_" + val[4]
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1

                        elif v1 == 'k' and v2 == '_' and v3 == '_':
                            id1 += "k" + "_" + val[4]
                            id2 += comb
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1



                    elif valid_x1 and valid_x2 :
                        v1 = grid[x1][y1]
                        v2 = grid[x2][y2]

                        if(v1 == '_' and v2 == '_'):
                            id1 += comb
                            id2 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1

                        elif v1 == '_' and v2 == 'k':
                            id1 += comb
                            id2 += "k" + "_" + val[4]
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                        

                        elif v1 == 'k' and v2 == '_':
                            id1 += "k" + "_" + val[4]
                            id2 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            

                        

                    elif valid_x1 :
                        v1 = grid[x1][y1]

                        if(v1 == '_'):
                            id1 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0] + p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            
                            

                        elif v1 == 'k':
                            id1 += "k" + "_" + val[4]
                            transition[id_map[id]][action][id_map[id1]] = p[0] + p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            

                    elif not valid_x1:

                        transition[id_map[id]][action][id_map[id]] = p[0] + p[1] + p[2]
                        reward[id_map[id]][action][id_map[id]] = -1
                            


                    grid[doorx][doory] = 'd'

                elif val[3] == "k" and val[4] == "ng":
                    grid[doorx][doory] = '_'
                    
                    valid_x1 = is_valid(x1,y1)
                    valid_x2 = is_valid(x2,y2)
                    valid_x3 = is_valid(x3,y3)


                    if valid_x1 and valid_x2 and valid_x3:
                        v1 = grid[x1][y1]
                        v2 = grid[x2][y2]
                        v3 = grid[x3][y3]

                        if (v1 == '_' or v1 == 'k') and (v2 == '_' or v2 == 'k') and (v3 == '_' or v3 == 'k'):
                            id1 += comb
                            id2 += comb
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1

                        elif (v1 == '_' or v1 == 'k') and (v2 == '_' or v2 == 'k') and v3 == 'g':
                            id1 += comb
                            id2 += comb
                            id3 += val[3] + "_" + "g"
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = 0

                        elif (v1 == '_' or v1 == 'k') and v2 == 'g' and (v3 == '_' or v3 == 'k'):
                            id1 += comb
                            id2 += val[3] + "_" + "g"
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = 0
                            reward[id_map[id]][action][id_map[id3]] = -1

                        elif v1 == 'g' and (v2 == '_' or v2 == 'k') and (v3 == '_' or v3 == 'k'):
                            id1 += val[3] + "_" + "g"
                            id2 += comb
                            id3 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1]
                            transition[id_map[id]][action][id_map[id3]] = p[2]
                            reward[id_map[id]][action][id_map[id1]] = 0
                            reward[id_map[id]][action][id_map[id2]] = -1
                            reward[id_map[id]][action][id_map[id3]] = -1

                    elif valid_x1 and  valid_x2:
                        v1 = grid[x1][y1]
                        v2 = grid[x2][y2]

                        if(v1 == '_' or v1 == 'k') and (v2 == '_' or v2 == 'k'):
                            id1 += comb
                            id2 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = -1
                            

                        elif (v1 == '_' or v1 == 'k') and v2 == 'g':
                            id1 += comb
                            id2 += val[3] + "_" + "g"
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1
                            reward[id_map[id]][action][id_map[id2]] = 0

                        elif v1 == 'g' and (v2 == '_' or v2 == 'k'):
                            id1 += val[3] + "_" + "g"
                            id2 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0]
                            transition[id_map[id]][action][id_map[id2]] = p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = 0
                            reward[id_map[id]][action][id_map[id2]] = -1

                    elif valid_x1:

                        v1 = grid[x1][y1]
                        if(v1 == '_' or v1 == 'k'):
                            id1 += comb
                            transition[id_map[id]][action][id_map[id1]] = p[0] + p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = -1

                        else:
                            id1 += val[3] + "_" + "g"
                            transition[id_map[id]][action][id_map[id1]] = p[0] + p[1] + p[2]
                            reward[id_map[id]][action][id_map[id1]] = 0

                    elif not valid_x1 :
                        transition[id_map[id]][action][id_map[id]] = p[0] + p[1] + p[2]
                        reward[id_map[id]][action][id_map[id]] = -1    

                    grid[doorx][doory] = 'd'

                else:
                    transition[id_map[id]][action][id_map[id]] = p[0] + p[1] + p[2]
                    reward[id_map[id]][action][id_map[id]] = 0

    mdpPrinter(numStates,numActions,transition,reward,discount)


createMDP(sys.argv[2])

                        


                    
                    
                    

