"""Forward Euler solver for the semantic field equation.

The solver evolves:

    d(phi) / dt = D * laplacian(phi) - lambda * V(x) * phi

where phi is the current semantic meaning density, D controls spreading, and
V(x) is the precomputed semantic potential landscape from engine/potential.py.

Only the Python standard library is used.
"""

import json
import math
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from engine.injector import QueryInjector
    from engine.potential import SemanticPotential
    from engine.space import SemanticSpace
except ModuleNotFoundError:
    from injector import QueryInjector
    from potential import SemanticPotential
    from space import SemanticSpace

from model.trainer import Trainer


class FieldSolver:
    """Numerically evolve a semantic field until it reaches equilibrium."""

    def __init__(self, space, potential, lambda_coupling=2.0):
        """Store the grid, potential, and attraction strength.

        lambda_coupling sets how strongly the fixed semantic landscape pulls on
        the field. A value of 2.0 makes known vocabulary wells meaningful without
        letting them instantly dominate diffusion.
        """
        if lambda_coupling < 0.0:
            raise ValueError("lambda_coupling must be nonnegative")

        self.space = space
        self.potential = potential
        self.lambda_coupling = float(lambda_coupling)
        self.resolution = space.resolution
        self.total_points = space.total_points
        self.delta_x = 2.0 / (self.resolution - 1)

        if self.resolution < 2:
            raise ValueError("space resolution must be at least 2")

    def compute_laplacian(self, field):
        """Return the 4-neighbor discrete Laplacian for each grid point.

        Physical meaning:
        - The Laplacian compares a point with the average tendency of its nearby
          neighbors.
        - A positive spike has neighbors below it, so its Laplacian is negative
          and diffusion pushes it down.
        - A low valley has neighbors above it, so its Laplacian is positive and
          diffusion fills it in.
        - Repeated diffusion therefore spreads peaks, fills valleys, and moves
          the field toward equilibrium.

        The boundary condition is Dirichlet zero: outside the square grid,
        phi=0. That makes the semantic field leak away at the edge instead of
        wrapping around to the opposite side.
        """
        self._validate_field(field)

        laplacian = []
        resolution = self.resolution
        scale = self.delta_x * self.delta_x

        for index, center in enumerate(field):
            row = index // resolution
            column = index % resolution

            if row == 0:
                up = 0.0
            else:
                up = field[index - resolution]

            if row == resolution - 1:
                down = 0.0
            else:
                down = field[index + resolution]

            if column == 0:
                left = 0.0
            else:
                left = field[index - 1]

            if column == resolution - 1:
                right = 0.0
            else:
                right = field[index + 1]

            laplacian.append((up + down + left + right - (4.0 * center)) / scale)

        return laplacian

    def check_stability(self, D, delta_t):
        """Return whether delta_t is stable and the recommended time step.

        Derivation from von Neumann stability analysis for explicit diffusion:
        1. Ignore potential for the stability bound and analyze the stiffest
           diffusion term:

              phi_new = phi + r * (
                  phi_up + phi_down + phi_left + phi_right - 4 * phi
              )

           where r = D * delta_t / delta_x^2.
        2. A Fourier error mode is multiplied each step by:

              G = 1 - 4r + 2r cos(kx * delta_x) + 2r cos(ky * delta_x)

        3. The worst case is the highest-frequency checkerboard mode where
           cos(...) = -1 in both directions:

              G_min = 1 - 8r

        4. Stability needs |G| <= 1 for every mode, so:

              -1 <= 1 - 8r
               r <= 1/4
               delta_t <= delta_x^2 / (4D)

        The potential term can also amplify because wells are negative, so this
        bound is a diffusion guarantee rather than a proof for every possible
        landscape. Normalization after each step keeps the semantic field scale
        bounded while preserving the relative settled shape.
        """
        if D < 0.0:
            raise ValueError("D must be nonnegative")
        if delta_t <= 0.0:
            raise ValueError("delta_t must be positive")

        if D == 0.0:
            return True, delta_t

        max_delta_t = (self.delta_x * self.delta_x) / (4.0 * D)

        if delta_t > max_delta_t:
            return False, max_delta_t

        return True, delta_t

    def step(self, field, D, delta_t):
        """Advance the PDE by one explicit forward Euler step.

        Forward Euler derivation:
        - The PDE gives an instantaneous slope:

              d(phi)/dt = D * laplacian(phi) - lambda * V(x) * phi

        - Replace the time derivative with a finite difference:

              d(phi)/dt ~= (phi_new - phi_old) / delta_t

        - Solve for phi_new:

              phi_new = phi_old + delta_t * (
                  D * laplacian(phi_old) - lambda * V(x) * phi_old
              )

        Diffusion spreads meaning outward. The potential term grows positive
        field mass inside negative semantic wells and damps it where V is
        positive. The final max-absolute normalization keeps the engine focused
        on field shape instead of unbounded amplitude.
        """
        self._validate_field(field)
        if D < 0.0:
            raise ValueError("D must be nonnegative")
        if delta_t <= 0.0:
            raise ValueError("delta_t must be positive")

        landscape = self._landscape()
        laplacian = self.compute_laplacian(field)
        new_field = []

        for index, value in enumerate(field):
            slope = (
                (D * laplacian[index])
                - (self.lambda_coupling * landscape[index] * value)
            )
            new_field.append(value + (delta_t * slope))

        return self._normalize(new_field)

    def solve(self, initial_field, D, max_iterations=500, epsilon=1e-4, delta_t=0.1):
        """Evolve initial_field until max pointwise change drops below epsilon."""
        self._validate_field(initial_field)
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

        stable, recommended_delta_t = self.check_stability(D, delta_t)
        if not stable:
            delta_t = recommended_delta_t

        field = self._normalize(list(initial_field))
        converged = False
        delta_final = 0.0
        iterations = 0

        for iteration in range(1, max_iterations + 1):
            new_field = self.step(field, D, delta_t)
            delta_final = self._max_delta(field, new_field)
            iterations = iteration

            if iteration % 50 == 0:
                print(
                    "iteration={iteration} max_delta={delta:.6f} peaks_above_0.5={peaks}".format(
                        iteration=iteration,
                        delta=delta_final,
                        peaks=self.count_peaks(new_field, threshold=0.5),
                    )
                )

            field = new_field

            if delta_final < epsilon:
                converged = True
                break

        return {
            "field": field,
            "iterations": iterations,
            "converged": converged,
            "delta_final": delta_final,
            "peaks_found": self.count_peaks(field, threshold=0.5),
        }

    def get_phase_params(self, phase):
        """Return (delta_t, epsilon, max_iterations) for a semantic phase.

        crystal:
            Specific, low-temperature queries should move carefully and settle
            tightly. Smaller delta_t and epsilon preserve sharp distinctions.

        liquid:
            Balanced queries tolerate a moderate step size and convergence
            threshold because the target meaning is neither exact nor vague.

        gas:
            Vague, high-temperature queries should diffuse broadly. A larger
            step and looser epsilon are physically appropriate because the
            answer is inherently approximate.
        """
        if phase == "crystal":
            return 0.05, 1e-5, 800
        if phase == "liquid":
            return 0.1, 1e-4, 500
        if phase == "gas":
            return 0.15, 5e-4, 300

        raise ValueError("phase must be 'crystal', 'liquid', or 'gas'")

    def count_peaks(self, field, threshold=0.5):
        """Count local positive maxima above threshold using 4-neighbors."""
        self._validate_field(field)

        count = 0
        resolution = self.resolution

        for index, value in enumerate(field):
            if value <= threshold:
                continue

            row = index // resolution
            column = index % resolution
            is_peak = True

            if row > 0 and field[index - resolution] > value:
                is_peak = False
            if row < resolution - 1 and field[index + resolution] > value:
                is_peak = False
            if column > 0 and field[index - 1] > value:
                is_peak = False
            if column < resolution - 1 and field[index + 1] > value:
                is_peak = False

            if is_peak:
                count += 1

        return count

    def _landscape(self):
        if getattr(self.potential, "landscape", None) is None:
            return self.potential.compute_landscape()
        return self.potential.landscape

    def _validate_field(self, field):
        if len(field) != self.total_points:
            raise ValueError("field must contain one value per grid point")

    def _normalize(self, field):
        max_abs = max((abs(value) for value in field), default=0.0)

        if max_abs == 0.0:
            return list(field)

        return [value / max_abs for value in field]

    def _max_delta(self, previous, current):
        return max(
            abs(current_value - previous_value)
            for previous_value, current_value in zip(previous, current)
        )


def _load_vocabulary():
    path = os.path.join(PROJECT_ROOT, "data", "vocabulary.json")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_trained_model():
    trainer = Trainer(epochs=0)
    trainer.load_existing_best_weights()
    return trainer


def _gaussian_field(space, center, sigma):
    field = []
    sigma_squared = sigma * sigma

    for point in space.coordinates:
        dx = point[0] - center[0]
        dy = point[1] - center[1]
        distance_squared = (dx * dx) + (dy * dy)
        field.append(math.exp(-distance_squared / (2.0 * sigma_squared)))

    max_value = max(field) if field else 0.0
    if max_value == 0.0:
        return field
    return [value / max_value for value in field]


def _side_by_side(left, right, gap="    "):
    left_lines = left.splitlines()
    right_lines = right.splitlines()
    width = max((len(line) for line in left_lines), default=0)
    height = max(len(left_lines), len(right_lines))
    lines = []

    for index in range(height):
        left_line = left_lines[index] if index < len(left_lines) else ""
        right_line = right_lines[index] if index < len(right_lines) else ""
        lines.append(left_line.ljust(width) + gap + right_line)

    return "\n".join(lines)


def run_tests():
    """Run file-local demonstrations for the semantic field solver."""
    vocabulary = _load_vocabulary()
    space = SemanticSpace(resolution=51)
    potential = SemanticPotential(space, vocabulary)
    potential.compute_landscape()
    solver = FieldSolver(space, potential, lambda_coupling=2.0)

    print("a. Gaussian bump at center evolves into semantic potential wells")
    center_bump = _gaussian_field(space, (0.0, 0.0), sigma=0.12)
    print("Initial center bump:")
    print(space.visualize(center_bump, width=36, height=16))
    bump_result = solver.solve(center_bump, D=0.08, max_iterations=200, epsilon=1e-4)
    print(
        "Settled center bump: iterations={iterations} converged={converged} peaks={peaks}".format(
            iterations=bump_result["iterations"],
            converged=bump_result["converged"],
            peaks=bump_result["peaks_found"],
        )
    )
    print(space.visualize(bump_result["field"], width=36, height=16))
    print()

    print("b. Stability check for D=0.4")
    stable, recommended = solver.check_stability(D=0.4, delta_t=0.1)
    print(f"delta_x={solver.delta_x:.6f}")
    print(f"delta_t=0.1 stable={stable}")
    print(f"max stable delta_t={recommended:.6f}")
    print()

    model = _build_trained_model()
    injector = QueryInjector(space, vocabulary, model)

    print('c. Full solve for "best running shoe under $80"')
    running_injection = injector.inject("best running shoe under $80")
    running_delta_t, running_epsilon, running_max_iterations = solver.get_phase_params(
        running_injection["phase"]
    )
    running_result = solver.solve(
        running_injection["initial_field"],
        running_injection["diffusion"],
        max_iterations=running_max_iterations,
        epsilon=running_epsilon,
        delta_t=running_delta_t,
    )
    print(
        "phase={phase} D={D:.3f} iterations={iterations} converged={converged} peaks={peaks}".format(
            phase=running_injection["phase"],
            D=running_injection["diffusion"],
            iterations=running_result["iterations"],
            converged=running_result["converged"],
            peaks=running_result["peaks_found"],
        )
    )
    running_ascii = space.visualize(running_result["field"], width=36, height=16)
    print(running_ascii)
    print()

    print('d. Full solve for "something warm" with gas-phase solver parameters')
    warm_injection = injector.inject("something warm")
    # The current injector may classify "something warm" as liquid because the
    # known token "warm" lowers the average uncertainty. For this solver test we
    # intentionally use gas parameters to demonstrate loose convergence for a
    # vague natural-language prompt.
    warm_solver_phase = "gas"
    warm_delta_t, warm_epsilon, warm_max_iterations = solver.get_phase_params(
        warm_solver_phase
    )
    warm_result = solver.solve(
        warm_injection["initial_field"],
        warm_injection["diffusion"],
        max_iterations=warm_max_iterations,
        epsilon=warm_epsilon,
        delta_t=warm_delta_t,
    )
    print(
        "injector_phase={injector_phase} solver_phase={solver_phase} "
        "D={D:.3f} iterations={iterations} converged={converged} peaks={peaks}".format(
            injector_phase=warm_injection["phase"],
            solver_phase=warm_solver_phase,
            D=warm_injection["diffusion"],
            iterations=warm_result["iterations"],
            converged=warm_result["converged"],
            peaks=warm_result["peaks_found"],
        )
    )
    warm_ascii = space.visualize(warm_result["field"], width=36, height=16)
    print(warm_ascii)
    print()

    print("e. Settled fields side by side")
    print("Left: best running shoe under $80    Right: something warm")
    print(_side_by_side(running_ascii, warm_ascii))


if __name__ == "__main__":
    run_tests()
