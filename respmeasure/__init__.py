"""Prototype for quantitative causal responsibility (CAR/CPR/CCR) in gamma-ATL.

Implements the definitions of the AAMAS 2027 paper: plans, outcome shares
(Def. 13), qualitative CAR/CPR/CCR (Defs. 10-12, Alg. 1) and their degrees
under the counting, probabilistic and entropy measures (Defs. 14-16, Alg. 2).
"""
from .model import Model, Profile
from .formula import (Prop, Not, And, Or, TRUE, FALSE, Next, Until, Release,
                      eventually, always)
from .plans import Plan, plan_from_words, all_plans, deviations, restrict
from .shares import share, MEASURES
from .qualitative import car, cpr, ccr
from .degrees import degree_car, degree_cpr, degree_ccr
