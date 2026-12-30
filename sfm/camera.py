"""Modelo fisheye del laboratorio 5 (Pablo Hormigo Jiménez y Sergio Hernández Redondo),
adaptado a una sola cámara."""
import numpy as np

def kb_d(theta, k):
    # d(theta) = theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9 (Horner)
    t2 = theta * theta
    return theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


class KannalaBrandt:
    def __init__(self, D, K, theta_max=np.pi/2, n=4096):
        self.D = D
        self.K = K
        self.K_inv = np.linalg.inv(self.K)
        self.theta_max = theta_max
        # Lookup table to invert d(theta): it has to be monotonic in [0, theta_max]
        self.theta_tab = np.linspace(0.0, theta_max, n)
        self.d_tab = kb_d(self.theta_tab, D)
        assert np.all(np.diff(self.d_tab) > 0)

    # Sphere -> Plane
    def project(self, X):
        """ 3D points in the camera frame (3,) or (3xN) -> homogeneous pixels (3,) or (3xN) """
        X = np.asarray(X, dtype=float)

        R = np.hypot(X[0], X[1])
        theta = np.arctan2(R, X[2])
        phi = np.arctan2(X[1], X[0])

        d = kb_d(theta, self.D)
        x = np.stack((d*np.cos(phi), d*np.sin(phi), np.ones_like(d)))
        return self.K @ x

    def invD(self, r):
        # Find the angle theta that corresponds to the radius r (linear interpolation in the table)
        return np.interp(r, self.d_tab, self.theta_tab)

    def unproject(self, u):
        """ Homogeneous pixel (3,) -> unit ray (3,) in the camera frame """
        x = self.K_inv @ u

        r = np.sqrt((x[0]**2 + x[1]**2) / x[2]**2)
        theta = self.invD(r)
        phi = np.arctan2(x[1], x[0])

        return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])

    def unproject_roots(self, u):
        """ Same as unproject, but solving d(theta) = r as a degree 9 polynomial instead of the table """
        x = self.K_inv @ u

        r = np.sqrt((x[0]**2 + x[1]**2) / x[2]**2)
        coeffs = [self.D[3], 0, self.D[2], 0, self.D[1], 0, self.D[0], 0, 1, -r]

        # Of the 9 roots, the valid one is real and inside [0, theta_max]
        roots = np.roots(coeffs)
        real = roots[np.abs(roots.imag) < 1e-9].real
        theta = real[(real >= 0) & (real <= self.theta_max)].min()

        phi = np.arctan2(x[1], x[0])

        return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


################################ 2.2 Triangulation based on planes #######################

def triangulate(v1, v2, T_c1c2):
    """
    -input:
        v1, v2: (3,) rays of the same point in camera 1 and camera 2
        T_c1c2: (4x4) pose of camera 2 w.r.t. camera 1 (takes points from camera 2 to camera 1)
    -output:
        X: (3,) triangulated point in camera 2
    Each ray defines 2 planes that contain it: one with the optical axis (sym) and one perpendicular to it (bot).
    """
    PI_sym1 = np.array([-v1[1], v1[0], 0, 0])
    PI_bot1 = np.array([-v1[2]*v1[0], -v1[2]*v1[1], v1[0]**2 + v1[1]**2, 0])
    PI_sym2 = np.array([-v2[1], v2[0], 0, 0])
    PI_bot2 = np.array([-v2[2]*v2[0], -v2[2]*v2[1], v2[0]**2 + v2[1]**2, 0])

    # Planes of camera 1 expressed in camera 2: PI_2 = T_c1c2^T PI_1
    PI_sym1_2 = T_c1c2.T @ PI_sym1
    PI_bot1_2 = T_c1c2.T @ PI_bot1

    A = np.vstack((PI_sym1_2, PI_bot1_2, PI_sym2, PI_bot2))

    U, S, Vt = np.linalg.svd(A)
    if abs(Vt[-1, 3]) < 1e-12:
        return np.full(3, np.nan)
    return Vt[-1, :3] / Vt[-1, 3]


def load_calibration(path):
    # Formato OpenCV YAML del proyecto (incluye la cabecera %YAML:1.0).
    data = {}
    with open(path) as f:
        for line in f:
            if line.startswith('Camera.'):
                key, value = line.split(':', 1)
                data[key.strip()] = value.split('#')[0].strip()
    if data['Camera.type'].strip('"\'') != 'KannalaBrandt8':
        raise ValueError('Se esperaba KannalaBrandt8')
    fx, fy, cx, cy = [float(data['Camera.' + k]) for k in ('fx', 'fy', 'cx', 'cy')]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    D = np.array([float(data['Camera.k' + str(i)]) for i in range(1, 5)])
    kb = KannalaBrandt(D, K)
    kb.size = (int(data['Camera.width']), int(data['Camera.height']))
    return kb


def pixel_rays(kb, pixels):
    """Nx2 píxeles distorsionados -> Nx3 rayos unitarios; NaN fuera del modelo."""
    u = np.vstack((pixels.T, np.ones(len(pixels))))
    x = kb.K_inv @ u
    radius = np.hypot(x[0], x[1])
    rays = kb.unproject(u).T
    rays[(radius >= kb.d_tab[-1]) | (rays[:, 2] < 1e-4)] = np.nan
    return rays


def normalized_pixels(rays):
    return np.ascontiguousarray(rays[:, :2] / rays[:, 2:3], dtype=np.float64)


def project(kb, T_cw, X):
    """Nx3 puntos del mundo -> Nx2 píxeles originales, y profundidad."""
    Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
    return kb.project(Xc.T)[:2].T, Xc[:, 2]
