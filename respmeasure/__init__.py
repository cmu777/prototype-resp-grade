"""Prototype for quantitative causal responsibility (CAR/CPR/CCR) in gamma-ATL.

Implements the definitions of the AAMAS'27 submission: plans, outcome shares
(Def. "Outcome share"), qualitative CAR/CPR/CCR (Alg. 1) and their degrees
under the proportional, probabilistic and entropy measures (Alg. 2).
"""
from .model import Model, Profile
from .formula import (Prop, Not, And, Or, TRUE, FALSE, Next, Until, Release,
                      eventually, always)
from .plans import Plan, plan_from_words, all_plans, deviations, restrict
from .shares import share, MEASURES
from .qualitative import car, cpr, ccr
from .degrees import degree_car, degree_cpr, degree_ccr
