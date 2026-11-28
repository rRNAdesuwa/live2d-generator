"""Project a rounded fringe and bend a free hanging strand in registered canvas pixels."""
import numpy as np

from cubism_attachment import smooth


def strand_points(image, tie, tip, side, center, offset=(0, 0)):
    """Follow opaque sections on the same side of the source image from knot to tip."""
    alpha = np.asarray(image.getchannel("A"))
    tx, ty = map(int, offset)
    root, end = np.asarray(tie, dtype=float), np.asarray(tip, dtype=float)
    line = [root]
    for fraction in (.22, .44, .65, .83):
        target = root + fraction*(end-root)
        y = int(round(target[1])) - ty
        row = np.flatnonzero(alpha[y] >= 160) + tx
        row = row[row < center] if side=="viewer_left" else row[row > center]
        if not len(row):
            raise ValueError(f"Check the strand centre line near source row {y+ty}")
        runs = np.split(row, np.flatnonzero(np.diff(row)>1)+1)
        run = min(runs, key=lambda a: np.min(abs(a-target[0])))
        # Where the strand joins the scalp, keep to the expected knot-to-tip path.
        x = int(np.clip(target[0], np.quantile(run,.28), np.quantile(run,.72)))
        line.append([x,y+ty])
    return np.asarray([*line,end],dtype=float)


def fringe_projection(points, landmarks, yaw, pitch):
    """Foreshorten the far half and expose the near half before applying the head transform."""
    points = np.asarray(points,dtype=float)
    left, middle, right = landmarks
    radius = max(1., (right[0]-left[0])/2)
    u = (points[:,0]-middle[0])/radius
    # A smooth convex depth profile stays bounded outside the forehead and at the knots.
    depth = radius*(1/(1+u*u)-.72)
    result = points.copy()
    result[:,0] += .48*depth*np.sin(yaw) - .20*radius*np.tanh(u)*(1-np.cos(yaw))
    result[:,1] -= .16*depth*np.sin(pitch)
    return result


def bend_chain(rest, root, tip_shift_x):
    """Choose the horizontal bend; solve height link by link at the neutral segment length."""
    delta = np.diff(rest,axis=0)
    lengths = np.linalg.norm(delta,axis=1)
    if np.any(lengths<=0) or np.any(delta[:,1]<=0):
        raise ValueError("Use distinct strand landmarks descending from the knot to the tip")
    distance = np.r_[0,np.cumsum(lengths)] / lengths.sum()
    weight = distance*(2-distance)
    x = rest[:,0] + (root[0]-rest[0,0])*(1-weight) + tip_shift_x*weight
    dx = np.clip(np.diff(x),-.96*lengths,.96*lengths)
    dy = np.sqrt(np.maximum(0.,lengths**2-dx**2))
    return np.vstack((root, root+np.cumsum(np.c_[dx,dy],axis=0)))


def strand_surface(points, rest, bent):
    """Transport each cross-section with its centre line so bending also preserves lock width."""
    y = points[:,1]
    def interpolate(values):
        return np.column_stack([np.interp(y,rest[:,1],v) for v in values.T])
    rest_center = interpolate(rest)
    bent_center = interpolate(bent)
    rest_links = np.diff(rest,axis=0)
    bent_links = np.diff(bent,axis=0)
    angles = np.arctan2(bent_links[:,1],bent_links[:,0])-np.arctan2(rest_links[:,1],rest_links[:,0])
    rotation = np.interp(y,(rest[1:,1]+rest[:-1,1])/2,np.unwrap(angles))
    dx,dy = (points-rest_center).T
    cos,sin = np.cos(rotation),np.sin(rotation)
    return bent_center+np.c_[cos*dx-sin*dy,sin*dx+cos*dy]


def scalp_blend(points, line, middle_x, cap_bottom):
    lateral = abs((points[:,0]-middle_x)/(line[0,0]-middle_x))
    outer = smooth((lateral-.38)/.48)
    start = cap_bottom*(1-outer)+line[0,1]*outer
    return smooth((points[:,1]-start)/max(4.,.18*(line[-1,1]-line[0,1])))
