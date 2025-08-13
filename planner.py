import numpy as np
import sys
import pulp as plp

class MDP():
    def initMDP(self):
        data = open(self.path,"r")
        for lines in data:
            # lines.replace("  "," ")
            tokens = lines.split()
            if(tokens[0] == "numStates"):
                self.num_states = int(tokens[1])
            elif(tokens[0] == "numActions"):
                self.num_actions = int(tokens[1])
            elif(tokens[0] == "end"):
                self.end = int(tokens[1])
            elif(tokens[0] == "discount"):
                self.discount = float(tokens[1])
            elif(tokens[0] == "mdptype"):
                self.mdptype = tokens[1]
        self.policy = np.zeros(self.num_states,int)
    

    def initTransitionAndReward(self):
        data = open(self.path,"r")
        self.reward = np.zeros((self.num_states,self.num_actions,self.num_states))
        self.transition = np.zeros((self.num_states,self.num_actions,self.num_states))
        for lines in data:
            tokens = lines.split(' ')
            if(tokens[0] == "transition"):
                self.reward[int(tokens[1])][int(tokens[2])][int(tokens[3])] = float(tokens[4])
                self.transition[int(tokens[1])][int(tokens[2])][int(tokens[3])] = float(tokens[5])
        self.value = self.valuePolicy(self.policy)


    def valuePolicy(self,policy):
        B = np.zeros(self.num_states)
        A = np.zeros((self.num_states,self.num_states))
        for state in range(self.num_states):
            B[state] = -np.matmul(self.transition[state][policy[state]].T,self.reward[state][policy[state]])
            A[state] = self.discount*self.transition[state][policy[state]]
            A[state][state] -= 1

        B = B.T
        if(np.linalg.det(A) == 0):
            return np.linalg.pinv(A)@B
        return np.linalg.inv(A)@B


    def Q(self,s,a):
        Qval = 0
        for s1 in range(self.num_states):
            Qval += self.transition[s][a][s1]*(self.reward[s][a][s1] + self.discount*self.value[s1])
        return Qval


    def hpi(self):
        improving_states = []
            
        for state in range(self.num_states):
            Qval = self.Q(state,self.policy[state])
            for action in range(self.num_actions):
                if(self.Q(state,action) > Qval):
                    self.policy[state] = action
                    improving_states.append(state)
                    break
        
            self.value = self.valuePolicy(self.policy)

        while(len(improving_states) != 0):
            improving_states = []
            for state in range(self.num_states):
                Qval = self.Q(state,self.policy[state])
                for action in range(self.num_actions):
                    if(self.Q(state,action) > Qval):
                        self.policy[state] = action
                        improving_states.append(state)
                        break

            self.value = self.valuePolicy(self.policy)

        

    def lp(self):

        state_values = [plp.LpVariable(f"V({state_index})") for state_index in range(self.num_states)]
        problem = plp.LpProblem("MDP", plp.LpMaximize)

        problem += -plp.lpSum(state_values)

        for state in range(self.num_states):
            for action in range(self.num_actions):
                num_zero = np.nonzero(self.transition[state][action])[0]
                if num_zero.size > 0:
                    reward = np.dot(self.transition[state][action], self.reward[state][action])
                    value = self.discount * plp.lpSum(self.transition[state][action][next_state] * state_values[next_state] for next_state in num_zero)
                    problem += state_values[state] >= reward + value

        problem.solve(plp.PULP_CBC_CMD(msg=False))

        for state in range(self.num_states):
            self.value[state] = plp.value(state_values[state])

        for state in range(self.num_states):
            self.policy[state] = max(range(self.num_actions), key=lambda action: self.Q(state, action))

        
    def __init__(self,path):
        self.path = path
        self.num_states = 0
        self.num_actions = 0
        self.end = 0
        self.discount = 0
        self.mdptype = None
        self.reward = None
        self.transition = None
        self.policy = None
        self.value = None
        self.initMDP()
        self.initTransitionAndReward()






def init_planner(path,algorithm = None,policy = None):
    mdp = MDP(path)
    if policy != None:
        pi = open(policy,"r")
        state = 0
        for action in pi:
            mdp.policy[state] = int(action)
            state += 1

        mdp.value = mdp.valuePolicy(mdp.policy)
    
    if(algorithm == None and policy == None):
        mdp.lp()
    
    if(algorithm == "hpi" or algorithm == "pi"):
        mdp.hpi()
    
    if(algorithm == "lp"):
        mdp.lp()
    
    return mdp

def init_args(argv):
    if(len(argv) < 3):
        print("Number of arguments are less : ")
        print("planner.py --mdp [MDP]")
        print("planner.py --mdp [MDP] --algorithm [ALGORITHM]")
        print("planner.py --mdp [MDP] --policy [POLICY]")
        return 
    
    path = argv[2]
    mdp = None

    if(len(argv) == 5):
        if(argv[3] == "--algorithm"):
            mdp = init_planner(path,argv[4],None)
        else:
            mdp = init_planner(path,None,argv[4])

    else:
        mdp = init_planner(path,None,None)

    for state in range(mdp.num_states):
        print(str(mdp.value[state]) + " " + str(mdp.policy[state]))

    return mdp

mdp = init_args(sys.argv)


    



