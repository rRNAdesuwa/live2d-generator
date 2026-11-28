"""Measure the rendered strands, fringe spans and screen-space parallax of an SDK model."""
import numpy as np


def measure_turn(tracked, shape, poses, width):
    evidence, failures = {}, []
    tests = [("yaw_minus","neutral",1.),("yaw_plus","neutral",1.),
             ("yaw_minus_half","neutral",.5),("yaw_plus_half","neutral",.5),
             ("corner_00","pitch_minus",1.),("corner_10","pitch_minus",1.),
             ("corner_01","pitch_plus",1.),("corner_11","pitch_plus",1.)]
    for name in ("combined","combined_opposite"):
        if name+"_no_yaw" in poses:
            tests.append((name,name+"_no_yaw",.6))
    for side in ("minus","plus"):
        if "live_"+side+"_hold" in poses:
            tests.append(("live_"+side+"_hold","neutral",1.))
    fringe = shape["fringe"]
    for pose, base, fraction in tests:
        head = tracked[shape["heading"]]
        head_dx = head[pose][0]-head[base][0]
        if shape["shoulder_refs"]:
            head_dx -= np.mean([tracked[s][pose][0]-tracked[s][base][0] for s in shape["shoulder_refs"]])
        sign = np.sign(head_dx) if abs(head_dx)>.25 else np.sign(poses[pose]["parameters"].get("ParamAngleX",0))
        row = {"head_screen_direction":int(sign)}
        if len(fringe)==3:
            def spans(name):
                points=np.array([tracked[p][name] for p in fringe])
                # Project onto the real fringe chord to remove any common roll.
                axis=points[2]-points[0]
                return np.diff(points,axis=0)@(axis/max(.001,np.linalg.norm(axis)))
            before, after = spans(base),spans(pose)
            if np.min(before)<=.5 or np.min(after)<=.5:
                failures.append(f"{pose}: check the ordering and visibility of the three fringe locations")
            else:
                signed = sign * (after[0]/before[0] - after[1]/before[1])
                row["fringe"]={"before_px":before.tolist(),"after_px":after.tolist(),"near_far_difference":float(signed)}
                if signed < .045*fraction:
                    failures.append(f"{pose}: fringe near/far widths do not turn visibly in the head direction ({signed:.3f})")
        for side, line in shape["strands"].items():
            shoulder = tracked[shape["shoulders"][side]]
            cloth_dx=shoulder[pose][0]-shoulder[base][0]
            # Each material point is tracked through the exported mesh, independently of the authored warp.
            dx = np.array([tracked[p][pose][0]-tracked[p][base][0] for p in line])
            free = dx[-3:] if len(line)>=5 else dx[-1:]
            margin = -sign*np.r_[free,free-cloth_dx]
            row[side]={"screen_dx_px":dx.tolist(),"shoulder_dx_px":float(cloth_dx),"min_reverse_px":float(min(margin))}
            if min(margin) < max(.45,.008*width)*fraction:
                failures.append(f"{pose}: {side} lower hair is stationary or follows the head in screen/shoulder coordinates ({min(margin):.2f} px reverse)")
        evidence[pose]=row
    for side,line in shape["strands"].items():
        if len(line)<3:
            continue
        def lengths(pose):
            return np.linalg.norm(np.diff([tracked[p][pose] for p in line],axis=0),axis=1)
        rest=lengths("neutral")
        if np.min(rest)<1:
            raise ValueError("Use separate material samples along the hair strand")
        for pose in poses:
            actual=lengths(pose)
            strain=abs(actual-rest)/rest
            arc=actual.sum()/rest.sum()
            evidence.setdefault(pose,{}).setdefault(side,{}).update(arc_length_ratio=float(arc),segment_ratios=(actual/rest).tolist())
            if abs(arc-1)>.045 or np.any((strain>.095)&(abs(actual-rest)>1.5)):
                failures.append(f"{pose}: {side} hair changes length (arc {arc:.3f}, worst segment {max(strain):.1%})")
        if "live_settled" in poses:
            error=np.linalg.norm(tracked[line[-1]]["live_settled"]-tracked[line[-1]]["neutral"])
            evidence["live_settled"][side]["tip_return_error_px"]=float(error)
            if error>max(2.,.025*width):
                failures.append(f"After return to neutral {side} tip is still {error:.2f} px from rest")
    return evidence,failures
