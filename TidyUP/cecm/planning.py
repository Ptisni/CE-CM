# Author: Gerard Canal <gerard.canal@kcl.ac.uk>
# Script to parse the output of POPF and ReWrite planners and extract the plan and metrics of the best plan found
import re

class RewriteOutputParser:
    def __init__(self, output_str):
        # This RE gets splits all the plans in the output, keeping the metric (group 2), time (group 1), and full plan (group 3)
        plan_re = re.compile(r';+ Solution.+$\s+; Time (\d+.?\d+)(?:\s*;.*$\n)+; Metric value (.+)$\n((?:\d.*\(.*\).*$\n)+)', re.MULTILINE)
        actions_re = re.compile(r'(\d+.?\d*):\s+(\(.*\))\s+\[(\d+.?\d*)\](?:.*\((.*)\))?')

        plans = plan_re.findall(output_str)
        if plans: # Plan found
            plan = plans[-1] # Get the last plan
            self.time = float(plan[0])
            self.metric = float(plan[1])
            plan = actions_re.findall(plan[2])
            self.plan = [(float(a[0]), a[1], float(a[2])) + ((float(a[3]),) if len(a) == 4 else ()) for a in plan]
            self.makespan = PlanUtils.compute_plan_makespan(self.plan)
        else:
            self.time = self.metric = self.plan = self.makespan = None

class POPFOutputParser:
    def __init__(self, output_str):
        # This RE gets splits all the plans in the output, keeping the metric (group 1), time (group 2), and full plan (group 3)
        plan_re = re.compile(r';+ Plan found with metric (\d+.?\d*)$(?:\s*;.*$\n)+;\s*Time (\d+.?\d*)$\n((?:\d.*\(.*\).*$\n)+)', re.MULTILINE)
        actions_re = re.compile(r'(\d+.?\d*):\s+(\(.*\))\s+\[(\d+.?\d*)\]')

        plans = plan_re.findall(output_str)
        if plans: # Plan found
            plan = plans[-1] # Get the last plan
            self.metric = float(plan[0])
            self.time = float(plan[1])
            plan = actions_re.findall(plan[2])
            self.plan = [(float(a[0]), a[1], float(a[2])) for a in plan]
            self.makespan = PlanUtils.compute_plan_makespan(self.plan)
        else:
            self.time = self.metric = self.plan = self.makespan = None

class LPGTDOutputParser:
    def __init__(self, output_str):
        # This RE gets splits all the plans in the output, keeping the metric (group 4), time (group 2), and full plan (group 1), and duration (group 3)
        plan_re = re.compile(r'Plan computed:\s+Time:.*\]\s((?:\s\d.*\(.*\).*$\n)+)(?:.*\s)+?Solution found:\sTotal time:\s+(\d+.?\d*)\s(?:.*\s)+?Duration:\s+(\d+.?\d*)\sPlan quality:\s+(\d+.?\d*)', re.MULTILINE)
        actions_re = re.compile(r'(\d+.?\d*):\s+(\(.*\))\s+\[D:(\d+.?\d*);\sC:(\d+.?\d*)\]')

        plans = plan_re.findall(output_str)
        if plans: # Plan found
            plan = plans[-1] # Get the last plan
            self.metric = float(plan[3])
            self.time = float(plan[1])
            self.makespan = float(plan[2]) 
            plan = actions_re.findall(plan[0])
            self.plan = [(float(a[0]), a[1], float(a[2]), float(a[3])) for a in plan]
            if self.makespan != round(PlanUtils.compute_plan_makespan(self.plan),2):
                print('Makespan is different! Planner:', self.makespan, 'Ours:', round(PlanUtils.compute_plan_makespan(self.plan),2))
            #assert self.makespan == round(PlanUtils.compute_plan_makespan(self.plan),2)
        else:
            self.time = self.metric = self.plan = self.makespan = None

class PlanUtils:  
    @staticmethod
    def compute_plan_makespan(plan):
        # Plan format: 3-tuple list of (start_time, action, duration)
        makespan = plan[-1][0] + plan[-1][2]  # end of last action
        for i in range(len(plan)-2, 0, -1):
            ms = plan[i][0] + plan[i][2]
            if ms > makespan:
                makespan = ms
        return makespan
