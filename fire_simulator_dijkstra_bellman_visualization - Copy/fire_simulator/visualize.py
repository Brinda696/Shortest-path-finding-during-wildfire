# fire_simulator/visualize.py

import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch
from .fire_grid import FireGrid
from . import lcm10
from .fire_model import update_fire
from .pathfinding import (dijkstra_path, predict_fire_arrival_times,
                          time_aware_dijkstra_path, time_aware_bellman_ford_path, route_metrics)

def format_time(seconds: float) -> str:
    """Convert a number of seconds into HhMmSs string."""
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    parts = []
    if h:
        parts.append(f"{h}h")
    if m:
        parts.append(f"{m}min")
    # always show seconds if there’s no higher unit, or if s>0
    if s or not parts:
        parts.append(f"{s}sec")
    return "".join(parts)

def save_static_map(grid: FireGrid,
                    class_color_map: dict,
                    class_name_map: dict,
                    unknown_color=(0.6, 0.8, 1.0),
                    unknown_label="Other",
                    output_path="map_and_flammability.png"):
    """
    Saves a side-by-side figure of:
      • top-left:  Land-cover (colored by class_color_map)
      • top-right: per-cell flammability heatmap
      • bottom-left: legend for land-cover
      • bottom-right: horizontal colorbar for flammability
    """
    rows, cols = grid.rows, grid.cols

    # Build RGB landcover image
    rgb_lc = np.zeros((rows, cols, 3), dtype=float)
    for code, col in class_color_map.items():
        rgb_lc[grid.landcover == code] = col
    mask_unknown = ~np.isin(grid.landcover, list(class_color_map.keys()))
    rgb_lc[mask_unknown] = unknown_color

    # Create figure with 2×2 GridSpec
    fig = plt.figure(figsize=(10, 5.8), dpi=150)
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        height_ratios=[1, 0.22],
        width_ratios=[1, 1],
        hspace=0.12,
        wspace=0.1
    )

    # Top-left: landcover
    ax_lc = fig.add_subplot(gs[0, 0])
    ax_lc.imshow(rgb_lc, origin="upper")
    ax_lc.set_title("Land-Cover Map")
    ax_lc.axis("off")

    # Top-right: flammability
    ax_fm = fig.add_subplot(gs[0, 1])
    im = ax_fm.imshow(grid.flammability, cmap="YlOrBr", vmin=0, vmax=1, origin="upper")
    ax_fm.set_title("Flammability Map [0–1]")
    ax_fm.axis("off")

    # Bottom-left: legend for landcover
    ax_leg = fig.add_subplot(gs[1, 0])
    ax_leg.axis("off")
    present = set(np.unique(grid.landcover).tolist())      # list only classes that occur
    patches = [
        Patch(color=col, label=f"{code}  {class_name_map.get(code, str(code))}")
        for code, col in class_color_map.items() if code in present
    ]
    if mask_unknown.any():
        patches.append(Patch(color=unknown_color, label=unknown_label))
    ax_leg.legend(
        handles=patches,
        loc="center",
        ncol=3,
        fontsize="small",
        frameon=False
    )

    # Bottom-right: horizontal colorbar
    ax_cbar = fig.add_subplot(gs[1, 1])
    cbar = fig.colorbar(
        im,
        cax=ax_cbar,
        orientation="horizontal",
        label="Flammability"
    )
    ax_cbar.xaxis.set_ticks_position('bottom')

    # Save & close
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Saved static map to {output_path}")

def visualize_fire(
    sim,
    class_color_map: dict,
    delay_sec: float,
    steps_per_frame: int,
    *,
    record: bool = False,
    record_path: str = "fire_simulation.mp4",
    record_fps: int = 10,
    start: tuple[int, int] | None = None,
    goal: tuple[int, int] | None = None,
    elevation: np.ndarray | None = None,
    path_stride: int = 1,
    replan_every_frames: int = 1,
    walking_speed_mps: float = 1.2,
    uphill_seconds_per_m: float = 6.0,
    fire_safety_margin_s: float = 60.0,
    background_fade: float = 0.35,
    unknown_color: tuple = (0.6, 0.8, 1.0),
):
    """
    Interactive fire simulation with blitting, wind arrow + scale bar + optional video recording.
    Window is exactly the figure canvas (no extra margins) and centered on screen.
    Arrow sizing/positioning happens only inside update_frame.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from .fire_grid import FireGrid
    from .fire_model import update_fire

    # unpack
    grid       = sim.grid
    rows, cols = grid.rows, grid.cols
    cell_size  = grid.cell_size  # metres per pixel

    # static background
    rgb_bg = np.zeros((rows, cols, 3), float)
    for code, col in class_color_map.items():
        rgb_bg[grid.landcover == code] = col
    mask_unknown = ~np.isin(grid.landcover, list(class_color_map.keys()))
    rgb_bg[mask_unknown] = unknown_color
    # Pastel background: the official palette uses saturated red (Built-up) and
    # orange (Shrubland), which look like the fire front.  Fading the map toward
    # white keeps the dark-red front / grey burned scar unmistakable.
    rgb_bg = (1.0 - background_fade) * rgb_bg + background_fade * 1.0

    # overlay for burning/burned
    overlay = np.zeros((rows, cols, 4), float)

    # figure + axes (no margins)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_position([0, 0, 1, 1])
    ax.axis('off')
    ax.imshow(rgb_bg, origin='upper', interpolation='nearest')
    im_overlay = ax.imshow(overlay, origin='upper', interpolation='nearest')

    # Dynamic Dijkstra route overlay. Coordinates are (row, column).
    if start is None:
        start = (rows // 2, cols // 10)
    if goal is None:
        goal = (rows // 2, (cols * 9) // 10)
    if elevation is None:
        elevation = np.zeros((rows, cols), dtype=np.float32)
        print("No elevation raster supplied: uphill cost is disabled. "
              "Pass a DEM or a demo elevation array to enable uphill routing.")
    # Baseline: distance-only Dijkstra with currently burning/burned cells blocked.
    baseline_path = dijkstra_path(
        grid, start, goal, elevation, stride=1, uphill_weight=0.0,
        flammability_weight=0.0, fire_buffer_m=0.0,
        terrain_cost_factor={}, verbose=False,
    )
    fire_arrival = predict_fire_arrival_times(
        grid, wind_speed=sim.wind_speed, wind_dir_rad=sim.wind_direction
    )
    path = time_aware_dijkstra_path(
        grid, start, goal, elevation, fire_arrival,
        walking_speed_mps=walking_speed_mps,
        uphill_seconds_per_m=uphill_seconds_per_m,
        safety_margin_s=fire_safety_margin_s,
    )
    baseline_stats = route_metrics(baseline_path, grid, elevation,
                                   walking_speed_mps=walking_speed_mps,
                                   uphill_seconds_per_m=uphill_seconds_per_m)
    proposed_stats = route_metrics(path, grid, elevation,
                                   walking_speed_mps=walking_speed_mps,
                                   uphill_seconds_per_m=uphill_seconds_per_m)
    print("[comparison] Distance-only Dijkstra:", baseline_stats)
    print("[comparison] Time-aware fire-safe Dijkstra:", proposed_stats)
    if path:
        path_rows, path_cols = zip(*path)
    else:
        path_rows, path_cols = [], []
        print("No time-feasible initial route found. Try checking endpoints, fire, or safety margin.")
    route_line, = ax.plot(path_cols, path_rows, color="cyan",
                          linewidth=2.0, solid_capstyle="round",
                          zorder=10, label="Dijkstra route")
    ax.plot([start[1]], [start[0]], marker="o", color="lime", markeredgecolor="black",
            markersize=9, zorder=11, linestyle="none")
    ax.plot([goal[1]], [goal[0]], marker="*", color="yellow", markeredgecolor="black",
            markersize=14, zorder=11, linestyle="none")
    frame_counter = 0
    warned = set()

    def show_algorithm_comparison():
        """Open a separate comparison window; the fire animation keeps running."""
        # Bellman-Ford is O(VE). Compare on a shared, conservative coarse grid
        # so the interactive key does not freeze on the native 216x218 raster.
        stride = max(1, int(np.ceil(max(rows, cols) / 30)))
        cr = (rows + stride - 1) // stride
        cc = (cols + stride - 1) // stride
        coarse = FireGrid(cr, cc, cell_size * stride)
        coarse.landcover = np.zeros((cr, cc), dtype=np.int32)
        coarse.flammability = np.zeros((cr, cc), dtype=np.float32)
        coarse_elev = np.zeros((cr, cc), dtype=np.float64)
        coarse_fire = np.full((cr, cc), np.inf, dtype=np.float64)
        # Refresh fire-arrival predictions at the moment C is pressed, so the
        # comparison reflects the current animation state and current wind.
        comparison_fire_arrival = predict_fire_arrival_times(
            grid, wind_speed=sim.wind_speed, wind_dir_rad=sim.wind_direction
        )
        obstacle_codes = set(lcm10.OBSTACLE_CODES)
        for rr in range(cr):
            for cc2 in range(cc):
                r0, r1 = rr * stride, min((rr + 1) * stride, rows)
                c0, c1 = cc2 * stride, min((cc2 + 1) * stride, cols)
                lc_block = grid.landcover[r0:r1, c0:c1]
                state_block = grid.grid_state[r0:r1, c0:c1]
                elev_block = elevation[r0:r1, c0:c1]
                fire_block = comparison_fire_arrival[r0:r1, c0:c1]
                values, counts = np.unique(lc_block, return_counts=True)
                coarse.landcover[rr, cc2] = int(values[np.argmax(counts)])
                # If ANY native cell is a static obstacle, block the coarse cell.
                obstacle_values = [int(v) for v in values if int(v) in obstacle_codes]
                if obstacle_values:
                    coarse.landcover[rr, cc2] = obstacle_values[0]
                if np.any(state_block == FireGrid.BURNING):
                    coarse.grid_state[rr, cc2] = FireGrid.BURNING
                elif np.any(state_block == FireGrid.BURNED):
                    coarse.grid_state[rr, cc2] = FireGrid.BURNED
                coarse.flammability[rr, cc2] = float(np.mean(grid.flammability[r0:r1, c0:c1]))
                coarse_elev[rr, cc2] = float(np.mean(elev_block))
                # Earliest native fire arrival is conservative for safety.
                coarse_fire[rr, cc2] = float(np.min(fire_block))

        s_cell = (min(start[0] // stride, cr - 1), min(start[1] // stride, cc - 1))
        g_cell = (min(goal[0] // stride, cr - 1), min(goal[1] // stride, cc - 1))
        # Use identical coarse graph, fire deadlines, terrain and cost settings.
        import time as _time
        t0 = _time.perf_counter()
        d_path = time_aware_dijkstra_path(
            coarse, s_cell, g_cell, coarse_elev, coarse_fire,
            walking_speed_mps=walking_speed_mps,
            uphill_seconds_per_m=uphill_seconds_per_m,
            safety_margin_s=fire_safety_margin_s,
        )
        d_seconds = _time.perf_counter() - t0
        t0 = _time.perf_counter()
        b_path = time_aware_bellman_ford_path(
            coarse, s_cell, g_cell, coarse_elev, coarse_fire,
            walking_speed_mps=walking_speed_mps,
            uphill_seconds_per_m=uphill_seconds_per_m,
            safety_margin_s=fire_safety_margin_s,
        )
        b_seconds = _time.perf_counter() - t0

        d_stats = route_metrics(d_path, coarse, coarse_elev,
                                walking_speed_mps=walking_speed_mps,
                                uphill_seconds_per_m=uphill_seconds_per_m)
        b_stats = route_metrics(b_path, coarse, coarse_elev,
                                walking_speed_mps=walking_speed_mps,
                                uphill_seconds_per_m=uphill_seconds_per_m)

        # Display both routes on the same current fire snapshot.
        fig_cmp, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=120)
        fig_cmp.canvas.manager.set_window_title("Dijkstra vs Bellman-Ford comparison")
        fire_rgb = np.zeros((rows, cols, 3), dtype=float)
        fire_rgb[:] = rgb_bg
        burning_now = grid.grid_state == FireGrid.BURNING
        burned_now = grid.grid_state == FireGrid.BURNED
        fire_rgb[burning_now] = (0.65, 0.02, 0.02)
        fire_rgb[burned_now] = (0.25, 0.25, 0.25)
        for ax_cmp, route, color, title in (
            (axes[0], d_path, "deepskyblue", "Dijkstra"),
            (axes[1], b_path, "orange", "Bellman-Ford"),
        ):
            ax_cmp.imshow(fire_rgb, origin="upper", interpolation="nearest")
            if route:
                rr = [min(r * stride + stride // 2, rows - 1) for r, _ in route]
                ccs = [min(c * stride + stride // 2, cols - 1) for _, c in route]
                ax_cmp.plot(ccs, rr, color=color, linewidth=2.0, label=f"{title} route")
            start_plot = (min(s_cell[0] * stride + stride // 2, rows - 1),
                          min(s_cell[1] * stride + stride // 2, cols - 1))
            goal_plot = (min(g_cell[0] * stride + stride // 2, rows - 1),
                         min(g_cell[1] * stride + stride // 2, cols - 1))
            ax_cmp.scatter([start_plot[1]], [start_plot[0]], c="lime", edgecolors="black", s=55, zorder=5, label="Start (coarse cell)")
            ax_cmp.scatter([goal_plot[1]], [goal_plot[0]], c="yellow", edgecolors="black", marker="*", s=110, zorder=5, label="Goal (coarse cell)")
            ax_cmp.set_title(title)
            ax_cmp.set_xlim(-0.5, cols - 0.5)
            ax_cmp.set_ylim(rows - 0.5, -0.5)
            ax_cmp.legend(loc="lower right", fontsize=8)
            ax_cmp.set_xlabel("Column")
            ax_cmp.set_ylabel("Row")

        def metric_line(stats):
            if not stats["reachable"]:
                return "No time-safe route found"
            return (f"Cost: {stats['estimated_time_s']:.2f} s\n"
                    f"Distance: {stats['distance_m']:.1f} m\n"
                    f"Uphill: {stats['uphill_gain_m']:.1f} m")
        same = (d_stats["reachable"] and b_stats["reachable"] and
                abs(d_stats["estimated_time_s"] - b_stats["estimated_time_s"]) < 1e-6)
        fig_cmp.suptitle(
            f"Same coarse graph (stride={stride}; {cr*cc} cells) | "
            f"Global minimum costs match: {'YES' if same else 'NO / not both reachable'}\n"
            f"Dijkstra: {d_seconds:.4f}s    Bellman-Ford: {b_seconds:.4f}s\n"
            f"Dijkstra — {metric_line(d_stats)}     |     Bellman-Ford — {metric_line(b_stats)}",
            fontsize=9
        )
        fig_cmp.tight_layout(rect=(0, 0, 1, 0.84))
        fig_cmp.show()
        print("[algorithm comparison] Separate comparison window opened.")
        print(f"  Coarse grid: {cr}x{cc}, stride={stride}")
        print(f"  Dijkstra: {d_stats}, execution={d_seconds:.6f}s")
        print(f"  Bellman-Ford: {b_stats}, execution={b_seconds:.6f}s")


    # force draw so canvas size is known
    fig.canvas.draw()

    # resize & center window
    mgr = plt.get_current_fig_manager()
    ww, wh = fig.canvas.get_width_height()
    try:
        # Qt5
        mgr.window.resize(ww, wh)
        screen = mgr.window.screen().geometry()
        sw, sh = screen.width(), screen.height()
        mgr.window.move((sw - ww)//2, (sh - wh)//2)
    except Exception:
        try:
            # TkAgg
            mgr.window.wm_geometry(
                f"{ww}x{wh}+{(mgr.window.winfo_screenwidth()-ww)//2}"
                f"+{(mgr.window.winfo_screenheight()-wh)//2}"
            )
        except Exception:
            pass

    # Wind arrow and text (will be updated each frame)
    max_arrow_cell_size = 0.15 * min(rows, cols)
    print(f"Max arrow size: {max_arrow_cell_size:.2f} cells")
    center_x_arrow = max_arrow_cell_size
    print(f"Arrow center X: {center_x_arrow:.2f} cells")
    center_y_arrow = max_arrow_cell_size
    print(f"Arrow center Y: {center_y_arrow:.2f} cells")
    arrow = FancyArrowPatch(
        (center_x_arrow, center_y_arrow), (center_x_arrow, center_y_arrow),         # tail & head at center
        transform=ax.transData,
        color='black',
        arrowstyle='-|>',
        mutation_scale=20,
        linewidth=2
    )
    ax.add_patch(arrow)

    wind_text = ax.text(
        center_x_arrow, center_y_arrow - max_arrow_cell_size/1.5,
        "",
        transform=ax.transData,
        color='white', ha='center', va='center', fontsize='small',
        bbox=dict(facecolor='black', alpha=0.5, pad=2)
    )

    # 7) step/time text (axes coords)
    time_text = ax.text(
        center_x_arrow + max_arrow_cell_size, center_y_arrow - max_arrow_cell_size/1.5,
        "",
        transform=ax.transData,
        color='white', ha='center', va='center', fontsize='small',
        bbox=dict(facecolor='black', alpha=0.5, pad=2)
    )

    # 8) scale bar (axes coords), static length fraction
    total_m   = cols * cell_size
    candidates = np.array([1, 10, 100, 1_000, 10_000, 20_000, 50_000])
    max_bar    = total_m * 0.2
    choices    = candidates[candidates <= max_bar]
    scale_len  = choices[-1] if len(choices) else candidates[0]
    if scale_len >= 1_000:
        # display in km
        scale_val = scale_len // 1_000
        label = f"{scale_val} km"
    else:
        # display in m
        label = f"{scale_len} m"
    bar_len_cells = scale_len / cell_size
    bar_center_col = center_x_arrow
    bar_center_row = rows - 0.10 * rows
    bar_col0 = bar_center_col - bar_len_cells/2
    bar_col1 = bar_center_col + bar_len_cells/2
    bar_row  = bar_center_row
    ax.plot([bar_col0, bar_col1], [bar_row, bar_row], transform=ax.transData, color='black', linewidth=2)

    ax.text(
        center_x_arrow, rows - 0.10 * rows - 0.05 * rows,
        label,
        transform=ax.transData,
        color='black', ha='center', va='center', fontsize='small'
    )

    # 9) click to ignite
    def on_click(event):
        if event.inaxes is not ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        j = int(event.xdata + 0.5)
        i = int(event.ydata + 0.5)

        if not (0 <= i < rows and 0 <= j < cols):
            return

        if sim.grid.ignite(i, j):
            print(f"Fire ignited at cell ({i}, {j}).")
            print("The route will be recalculated on the next animation frame.")
        else:
            print(
                f"Cell ({i}, {j}) cannot be ignited. "
                "It may be non-flammable or already burning."
        )
        
        '''if event.inaxes is not ax or event.xdata is None:
            return
        j, i = int(event.xdata + 0.5), int(event.ydata + 0.5)
        if 0 <= i < rows and 0 <= j < cols:
            if not sim.grid.ignite(i, j):
                print(f"Cell ({i},{j}) is not flammable (water/buildings/bare) - no ignition.")'''
    fig.canvas.mpl_connect('button_press_event', on_click)

    # 10) optional recorder
    recording = {"on": False}
    if record:
        writer = FFMpegWriter(fps=record_fps)
        writer.setup(fig, record_path, dpi=150)
        recording["on"] = True

    def finish_recording(*_):
        """Close the mp4 exactly once (an unfinished mp4 is unplayable)."""
        if recording["on"]:
            recording["on"] = False
            writer.finish()
            print(f"✔ Saved video to {record_path}")

    # 11) frame update
    def update_frame(frame):
        nonlocal arrow, wind_text, time_text, path, frame_counter

        # advance simulation
        for _ in range(steps_per_frame):
            sim.step()

        # update fire overlay
        overlay[...,3] = 0.0
        mask_b = (grid.grid_state == FireGrid.BURNING)
        overlay[mask_b,:3] = (0.545,0.0,0.0); overlay[mask_b,3] = 0.9
        mask_d = (grid.grid_state == FireGrid.BURNED)
        overlay[mask_d,:3] = (0.212,0.212,0.212); overlay[mask_d,3] = 0.9
        im_overlay.set_data(overlay)

        # Re-plan periodically because newly burning/burned cells are obstacles.
        frame_counter += 1
        if replan_every_frames > 0 and frame_counter % replan_every_frames == 0:
            fire_arrival = predict_fire_arrival_times(
                grid, wind_speed=sim.wind_speed, wind_dir_rad=sim.wind_direction
            )
            path = time_aware_dijkstra_path(
                grid, start, goal, elevation, fire_arrival,
                walking_speed_mps=walking_speed_mps,
                uphill_seconds_per_m=uphill_seconds_per_m,
                safety_margin_s=fire_safety_margin_s,
            )
            '''if path:
                path_rows, path_cols = zip(*path)
                route_line.set_data(path_cols, path_rows)
            else:
                route_line.set_data([], [])'''
            
            if path:
                # A route satisfying the predicted fire-safety constraint exists.
                path_rows, path_cols = zip(*path)
                route_line.set_data(path_cols, path_rows)
                route_line.set_color("cyan")
                route_line.set_linestyle("-")
                route_line.set_label("Time-aware route")
            else:
                # No time-safe route: try ordinary Dijkstra while still
                # blocking cells that are already burning or have burned.
                fallback_path = dijkstra_path(
                    grid, start, goal, elevation,
                    stride=1,
                    uphill_weight=0.0,
                    flammability_weight=0.0,
                    fire_buffer_m=0.0,
                    terrain_cost_factor={},
                    verbose=False,
                )

                if fallback_path:
                    fallback_rows, fallback_cols = zip(*fallback_path)
                    route_line.set_data(fallback_cols, fallback_rows)
                    route_line.set_color("orange")
                    route_line.set_linestyle("--")
                    route_line.set_label("Fallback - NOT time-safe")
                    if "fallback" not in warned:
                        print(
                            "[route] No time-safe route found. "
                            "Showing an orange dashed fallback route. "
                            "It is NOT verified as safe from approaching fire."
                        )
                        warned.add("fallback")
                else:
                    route_line.set_data([], [])
                    if "noroute" not in warned:
                        print(
                            "[route] No route exists even when considering "
                            "only currently blocked cells."
                        )
                        warned.add("noroute")


            # Tell the user (once per cell) when the route no longer ends where asked.
            for name, cell in (("start", start), ("goal", goal)):
                state = grid.grid_state[cell]
                if state != FireGrid.UNBURNED and name not in warned:
                    warned.add(name)
                    print(f"[route] WARNING: the {name} cell {cell} is on fire / burned - "
                          f"the route now uses the nearest open cell instead.")
            if not path and "noroute" not in warned:
                warned.add("noroute")
                print("[route] WARNING: no safe route exists any more.")

        # — d) ARROW SIZING & POSITION
        arrow_size_frac     = sim.wind_speed / (sim.wind_speed_mu + 2*sim.wind_speed_sigma)
        arrow_cell_size     = arrow_size_frac * max_arrow_cell_size
        tail = (center_x_arrow, center_y_arrow)
        head = (center_x_arrow + arrow_cell_size * np.cos(sim.wind_direction),  center_y_arrow - arrow_cell_size * np.sin(sim.wind_direction))
        arrow.set_positions(tail, head)

        wind_kmh = sim.wind_speed * 3.6
        wind_text.set_text(f"{wind_kmh:.1f} km/h")

        elapsed_time = sim.step_count * sim.dt
        time_text.set_text(f"t={format_time(elapsed_time)}")

        # — f) record frame if desired
        if recording["on"]:
            writer.grab_frame()

        return [im_overlay, route_line, arrow, wind_text, time_text]

    def init_frame():
        """Draw frame 0 WITHOUT stepping the simulation (FuncAnimation would
        otherwise call update_frame twice for the first frame)."""
        return [im_overlay, route_line, arrow, wind_text, time_text]

    ani = FuncAnimation(fig, update_frame, frames=itertools.count(),
                        init_func=init_frame, blit=True,
                        interval=delay_sec * 1000, cache_frame_data=False)

    print("Press C to open the Dijkstra vs Bellman-Ford comparison window; press Q to quit.")

    # 12) quit‐key handler
    def on_key(event):
        if event.key in ('c', 'C'):
            show_algorithm_comparison()
        elif event.key in ('q','Q','escape'):
            ani.event_source.stop()
            plt.close(fig)
            finish_recording()
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', finish_recording)   # also when the X button is used

    # 13) show
    plt.show()
    return ani
