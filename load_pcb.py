import wx
import pcbnew
import numpy as np
import math
import taichi as ti
import time

if not wx.App.IsMainLoopRunning():
    app = wx.App(redirect=False)
else:
    app = wx.GetApp()

ti.init(arch=ti.metal)

class SlimeEnvironment:
    OBSTACLE_BOARD_EDGE = 1
    
    def __init__(self, pcb, layer_id, grid_cell_size_mm=0.25): # Default to 0.25mm, was 0.05 in image settings
        self.pcb = pcb
        self.layer_id = layer_id
        self.grid_cell_size_mm = grid_cell_size_mm
        self.grid_cell_size_nm = int(grid_cell_size_mm * 1e6)
        self.bbox_kicad_nm = None
        self.grid_origin_kicad_nm = None
        self.grid_width_cells = 0
        self.grid_height_cells = 0
        self.grid = None
        self._calculate_bounding_box()
        if self.bbox_kicad_nm is not None:
            self._initialize_grid()
            self._populate_obstacles()
        else:
            print(f"Error: Could not determine PCB bounding box for layer {pcb.GetLayerName(layer_id)}.")

    def _calculate_bounding_box(self):
        min_x, min_y, max_x, max_y = float('inf'), float('inf'), float('-inf'), float('-inf')
        found_items = False
        for item in self.pcb.GetDrawings():
            if item.GetLayer() == pcbnew.Edge_Cuts:
                bbox = item.GetBoundingBox()
                if bbox.GetWidth() > 0 and bbox.GetHeight() > 0:
                    min_x,max_y = min(min_x,bbox.GetX()),max(max_y,bbox.GetBottom())
                    min_y,max_x = min(min_y,bbox.GetY()),max(max_x,bbox.GetRight())
                    found_items = True
        if not found_items:
            bbox_all = self.pcb.GetBoundingBox(False,False)
            if bbox_all.GetWidth() > 0 and bbox_all.GetHeight() > 0:
                min_x,min_y,max_x,max_y = bbox_all.GetX(),bbox_all.GetY(),bbox_all.GetRight(),bbox_all.GetBottom()
                found_items = True
        if found_items:
            margin_nm = int(1 * 1_000_000)
            self.bbox_kicad_nm = (min_x-margin_nm, min_y-margin_nm, max_x+margin_nm, max_y+margin_nm)
        else: self.bbox_kicad_nm = None

    def _initialize_grid(self):
        if not self.bbox_kicad_nm: return
        min_x_nm,min_y_nm,max_x_nm,max_y_nm = self.bbox_kicad_nm
        self.grid_origin_kicad_nm = (min_x_nm,min_y_nm)
        width_nm,height_nm = max_x_nm-min_x_nm,max_y_nm-min_y_nm
        self.grid_width_cells = max(1, math.ceil(width_nm/self.grid_cell_size_nm if width_nm>0 else 1))
        self.grid_height_cells = max(1, math.ceil(height_nm/self.grid_cell_size_nm if height_nm>0 else 1))
        self.grid = np.zeros((self.grid_height_cells, self.grid_width_cells), dtype=np.uint8)
        print(f"Grid: {self.pcb.GetLayerName(self.layer_id)} {self.grid_width_cells}x{self.grid_height_cells} cells.")

    def _populate_obstacles(self):
        if self.grid is None or self.grid.size==0: return
        self.grid[0,:], self.grid[-1,:] = self.OBSTACLE_BOARD_EDGE, self.OBSTACLE_BOARD_EDGE
        self.grid[:,0], self.grid[:,-1] = self.OBSTACLE_BOARD_EDGE, self.OBSTACLE_BOARD_EDGE

    def kicad_to_grid(self, kicad_x_nm, kicad_y_nm):
        if not self.grid_origin_kicad_nm or self.grid_cell_size_nm==0: return None,None
        rel_x,rel_y = kicad_x_nm-self.grid_origin_kicad_nm[0], kicad_y_nm-self.grid_origin_kicad_nm[1]
        return int(math.floor(rel_x/self.grid_cell_size_nm)), int(math.floor(rel_y/self.grid_cell_size_nm))

@ti.data_oriented
class SlimeSimulationTaichi:
    def __init__(self, settings, environment_grid_shape, obstacle_data_np,
                 pad_locations_for_species_np,
                 initial_agent_spawn_coords_np, 
                 initial_agent_angles_np,       
                 num_effective_spawn_points_np,
                 all_spawn_tuples_for_pheromone_init_per_species): # Changed name for clarity
        
        self.settings = settings
        self.grid_width, self.grid_height = environment_grid_shape
        self.num_species = settings.get("num_species", 1)

        num_agents_list_py = settings.get("num_agents_per_species_list", [100] * self.num_species)
        if len(num_agents_list_py) != self.num_species and self.num_species > 0:
            default_count = num_agents_list_py[0] if num_agents_list_py else 100
            num_agents_list_py = [default_count] * self.num_species
        
        self.num_agents_per_species_ti = ti.field(dtype=ti.i32, shape=self.num_species)
        if self.num_species > 0:
            self.num_agents_per_species_ti.from_numpy(np.array(num_agents_list_py, dtype=np.int32))
        
        self.total_num_agents = sum(num_agents_list_py)
        if self.total_num_agents == 0 and self.num_species > 0:
            num_agents_list_py = [settings.get("min_agents_if_trace_exists", 50)] * self.num_species 
            if self.num_species > 0: self.num_agents_per_species_ti.from_numpy(np.array(num_agents_list_py, dtype=np.int32))
            self.total_num_agents = sum(num_agents_list_py)
            print(f"Warning: Total agents was 0, set default for {self.num_species} species to {self.total_num_agents} total.")


        self.agent_id_start_index = ti.field(dtype=ti.i32, shape=self.num_species + 1)
        if self.num_species > 0:
            self._calculate_agent_id_prefix_sum_kernel()

        self.num_initial_spawn_points_for_species = ti.field(dtype=ti.i32, shape=self.num_species)
        spawn_coords_cols = initial_agent_spawn_coords_np.shape[1] if initial_agent_spawn_coords_np.ndim == 3 and initial_agent_spawn_coords_np.shape[1] > 0 else 1

        self.initial_spawn_coords_ti = ti.field(dtype=ti.i32, shape=(self.num_species, spawn_coords_cols, 2))
        self.initial_angles_ti = ti.field(dtype=ti.f32, shape=(self.num_species, spawn_coords_cols))

        if self.num_species > 0:
            self.num_initial_spawn_points_for_species.from_numpy(num_effective_spawn_points_np)
            self.initial_spawn_coords_ti.from_numpy(initial_agent_spawn_coords_np)
            self.initial_angles_ti.from_numpy(initial_agent_angles_np)

        if self.total_num_agents > 0:
            self.agent_positions = ti.Vector.field(2, dtype=ti.f32, shape=self.total_num_agents)
            self.agent_angles = ti.field(dtype=ti.f32, shape=self.total_num_agents)
            self.agent_species_id = ti.field(dtype=ti.i32, shape=self.total_num_agents)
        else: 
            self.agent_positions = ti.Vector.field(2, dtype=ti.f32, shape=1); self.agent_angles = ti.field(dtype=ti.f32, shape=1); self.agent_species_id = ti.field(dtype=ti.i32, shape=1)
            
        self.pheromone_maps = ti.field(dtype=ti.f32, shape=(self.num_species, self.grid_width, self.grid_height))
        self.temp_pheromone_maps = ti.field(dtype=ti.f32, shape=(self.num_species, self.grid_width, self.grid_height))
        self.obstacle_map_ti = ti.field(dtype=ti.u8, shape=(self.grid_width, self.grid_height))
        if obstacle_data_np.size > 0: self.obstacle_map_ti.from_numpy(obstacle_data_np.T)
        self.pad_locations_map_ti = ti.field(dtype=ti.u8, shape=(self.num_species, self.grid_width, self.grid_height))
        if self.num_species > 0 and pad_locations_for_species_np.size > 0: self.pad_locations_map_ti.from_numpy(pad_locations_for_species_np)

        self.all_spawn_tuples_for_pheromone_init_py = all_spawn_tuples_for_pheromone_init_per_species # Store this Python list

        print(f"Taichi sim: {self.total_num_agents} agents, {self.num_species} species.")
        print(f"Grid size: {self.grid_width} (w) x {self.grid_height} (h).")
        self.reinitialize_simulation_state()

    @ti.kernel
    def _calculate_agent_id_prefix_sum_kernel(self):
        self.agent_id_start_index[0] = 0
        for i in range(self.num_species):
            self.agent_id_start_index[i+1] = self.agent_id_start_index[i] + self.num_agents_per_species_ti[i]

    def _python_preseed_pheromones(self, deposit_strength: float):
        if not hasattr(self, 'all_spawn_tuples_for_pheromone_init_py') or self.num_species == 0:
            return
        pheromones_np = self.pheromone_maps.to_numpy()
        for species_idx in range(self.num_species):
            if species_idx < len(self.all_spawn_tuples_for_pheromone_init_py):
                spawn_tuples_for_species = self.all_spawn_tuples_for_pheromone_init_py[species_idx]
                for gx, gy, _ in spawn_tuples_for_species:
                    if 0 <= gx < self.grid_width and 0 <= gy < self.grid_height:
                        pheromones_np[species_idx, gx, gy] = ti.min(1.0, pheromones_np[species_idx, gx, gy] + deposit_strength)
        self.pheromone_maps.from_numpy(pheromones_np)
        print(f"Pre-seeded pheromones with strength {deposit_strength}.")

    def reinitialize_simulation_state(self):
        if self.total_num_agents > 0: self.initialize_agents_kernel()
        if self.num_species > 0:
            self.pheromone_maps.fill(0)
            self.temp_pheromone_maps.fill(0)
            self. _python_preseed_pheromones(self.settings.get("initial_pheromone_deposit", 0.9))
        print("Simulation state reinitialized.")

    @ti.kernel
    def initialize_agents_kernel(self):
        for i in range(self.total_num_agents):
            species_id_for_agent = 0
            agent_idx_within_current_species = 0
            for s_idx in range(self.num_species):
                if i >= self.agent_id_start_index[s_idx] and i < self.agent_id_start_index[s_idx+1]:
                    species_id_for_agent = s_idx
                    agent_idx_within_current_species = i - self.agent_id_start_index[s_idx]
                    break 
            self.agent_species_id[i] = species_id_for_agent
            current_species_idx = species_id_for_agent
            spawn_x, spawn_y = ti.random() * self.grid_width * 0.5 + self.grid_width * 0.25, ti.random() * self.grid_height * 0.5 + self.grid_height * 0.25
            current_angle = ti.random() * 2.0 * np.pi
            num_spawn_locs = self.num_initial_spawn_points_for_species[current_species_idx]
            if num_spawn_locs > 0:
                spawn_loc_idx = agent_idx_within_current_species % num_spawn_locs
                grid_spawn_x = self.initial_spawn_coords_ti[current_species_idx, spawn_loc_idx, 0]
                grid_spawn_y = self.initial_spawn_coords_ti[current_species_idx, spawn_loc_idx, 1]
                spawn_x = ti.cast(grid_spawn_x, ti.f32) + 0.5 + (ti.random() - 0.5) * 0.1
                spawn_y = ti.cast(grid_spawn_y, ti.f32) + 0.5 + (ti.random() - 0.5) * 0.1
                initial_angle_from_trace = self.initial_angles_ti[current_species_idx, spawn_loc_idx]
                if not ti.math.isnan(initial_angle_from_trace):
                    if agent_idx_within_current_species % 2 == 0: # Bifurcation
                        current_angle = initial_angle_from_trace
                    else: 
                        current_angle = initial_angle_from_trace + np.pi 
                    current_angle += (ti.random() - 0.5) * 0.0872 # +/- 5 deg
            self.agent_positions[i], self.agent_angles[i] = [spawn_x, spawn_y], current_angle

    @ti.kernel
    def sense_steer_move_agents_kernel(self, move_speed: ti.f32, turn_speed: ti.f32,
                                       sensor_angle_rad: ti.f32, sensor_dist: ti.f32, dt: ti.f32,
                                       repulsion_threshold: ti.f32, turn_speed_repulsive: ti.f32,
                                       attraction_random_steer_strength: ti.f32):
        for i in range(self.total_num_agents):
            pos, angle, own_species = self.agent_positions[i], self.agent_angles[i], self.agent_species_id[i]
            s_c,s_l,s_r = ti.math.vec2(ti.cos(angle),ti.sin(angle)), ti.math.vec2(ti.cos(angle-sensor_angle_rad),ti.sin(angle-sensor_angle_rad)), ti.math.vec2(ti.cos(angle+sensor_angle_rad),ti.sin(angle+sensor_angle_rad))
            sc_p,sl_p,sr_p = pos+s_c*sensor_dist, pos+s_l*sensor_dist, pos+s_r*sensor_dist
            own_sc,own_sl,own_sr = self.get_pheromone_at(sc_p[0],sc_p[1],own_species), self.get_pheromone_at(sl_p[0],sl_p[1],own_species), self.get_pheromone_at(sr_p[0],sr_p[1],own_species)
            f_sc,f_sl,f_sr = 0.0,0.0,0.0
            for other_s_id in range(self.num_species):
                if other_s_id != own_species:
                    f_sc,f_sl,f_sr = ti.max(f_sc,self.get_pheromone_at(sc_p[0],sc_p[1],other_s_id)), ti.max(f_sl,self.get_pheromone_at(sl_p[0],sl_p[1],other_s_id)), ti.max(f_sr,self.get_pheromone_at(sr_p[0],sr_p[1],other_s_id))
            repulsion = False
            if f_sc > repulsion_threshold or f_sl > repulsion_threshold or f_sr > repulsion_threshold:
                repulsion = True
                if f_sc >= f_sl and f_sc >= f_sr and f_sc > repulsion_threshold * 0.9: angle += (ti.random()-0.5)*np.pi*0.9
                elif f_sl > f_sr and f_sl > repulsion_threshold: angle += turn_speed_repulsive*dt*(1.0+0.3*ti.random())
                elif f_sr > repulsion_threshold: angle -= turn_speed_repulsive*dt*(1.0+0.3*ti.random())
                else: angle += (ti.random()-0.5)*turn_speed_repulsive*dt*1.25
            if not repulsion:
                if own_sc > own_sl and own_sc > own_sr: angle += (ti.random()-0.5)*attraction_random_steer_strength*turn_speed
                elif own_sl > own_sr: angle -= turn_speed*dt
                elif own_sr > own_sl: angle += turn_speed*dt
                else: angle += (ti.random()-0.5)*0.75*turn_speed*dt
            new_pos = pos + ti.math.vec2(move_speed*ti.cos(angle)*dt, move_speed*ti.sin(angle)*dt)
            g_x,g_y = ti.cast(new_pos[0],ti.i32), ti.cast(new_pos[1],ti.i32)
            if self.is_obstacle(g_x,g_y): angle += (ti.random()-0.5)*np.pi
            else: self.agent_positions[i] = new_pos # REMOVED PAD TURNAROUND
            self.agent_angles[i] = angle
            
    @ti.kernel
    def deposit_pheromones_kernel(self, deposit_amount: ti.f32):
        for i in range(self.total_num_agents):
            pos, species = self.agent_positions[i], self.agent_species_id[i]
            grid_x, grid_y = ti.cast(pos[0], ti.i32), ti.cast(pos[1], ti.i32)
            if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height and \
               0 <= species < self.num_species:
                self.pheromone_maps[species, grid_x, grid_y] = ti.min(1.0, self.pheromone_maps[species, grid_x, grid_y] + deposit_amount)

    @ti.kernel
    def process_pheromones_kernel(self, decay_factor: ti.f32, diffuse_factor: ti.f32, food_emit_strength: ti.f32):
        for s, x, y in ti.ndrange(self.num_species, self.grid_width, self.grid_height):
            sum_pheromones, count = 0.0, 0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.grid_width and 0 <= ny < self.grid_height:
                        sum_pheromones += self.pheromone_maps[s, nx, ny]
                        count += 1
            self.temp_pheromone_maps[s, x, y] = sum_pheromones / count if count > 0 else self.pheromone_maps[s, x, y]

        for s, x, y in ti.ndrange(self.num_species, self.grid_width, self.grid_height):
            blended_val = self.pheromone_maps[s, x, y] * (1.0 - diffuse_factor) + self.temp_pheromone_maps[s, x, y] * diffuse_factor
            current_pheromone = blended_val * decay_factor
            if self.pad_locations_map_ti[s, x, y] == 1: # (species, W, H)
                current_pheromone += food_emit_strength
            self.pheromone_maps[s, x, y] = ti.min(1.0, current_pheromone)

    def step(self):
        if self.total_num_agents == 0: return # Skip step if no agents
        s = self.settings
        self.sense_steer_move_agents_kernel(s["move_speed"], s["turn_speed"],
                                            s["sensor_angle_deg"] * np.pi/180.0,
                                            s["sensor_dist_cells"], s["delta_time"],
                                            s["repulsion_threshold"], s["turn_speed_repulsive"],
                                            s["attraction_random_steer_strength"])
        self.deposit_pheromones_kernel(s["deposit_amount"])
        self.process_pheromones_kernel(s["decay_factor"], s["diffuse_factor"], s["food_emit_strength"])

    def get_agent_data_for_plot(self):
        if self.total_num_agents == 0:
            return np.array([]).reshape(0,2), np.array([]), np.array([])
        return self.agent_positions.to_numpy(), self.agent_angles.to_numpy(), self.agent_species_id.to_numpy()
    
    def get_pheromone_map_for_plot(self, species_id=0):
        if not (self.num_species > 0 and 0 <= species_id < self.num_species):
            h = self.grid_height if self.grid_height > 0 else 1
            w = self.grid_width if self.grid_width > 0 else 1
            return np.zeros((h, w))
        species_map_slice = self.pheromone_maps.to_numpy()[species_id, :, :]
        return species_map_slice.T

    @ti.func
    def get_pheromone_at(self, pos_x: ti.f32, pos_y: ti.f32, species_id: ti.i32) -> ti.f32:
        grid_x, grid_y = ti.cast(pos_x, ti.i32), ti.cast(pos_y, ti.i32)
        pheromone_val = 0.0
        if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height and \
           0 <= species_id < self.num_species:
            pheromone_val = self.pheromone_maps[species_id, grid_x, grid_y]
        return pheromone_val

    @ti.func
    def is_obstacle(self, x: ti.i32, y: ti.i32) -> bool:
        is_obs = False
        if not (0 <= x < self.grid_width and 0 <= y < self.grid_height):
            is_obs = True
        elif self.obstacle_map_ti[x, y] != 0:
            is_obs = True
        return is_obs


# --- Main Script Execution ---
pcb_file = '/Users/carlosborne/Documents/Projects/Slime PCB/ATtiny85UNOProgrammer-main/pcb/ATTiny_programmer_Uno.kicad_pcb' # CHANGED PCB
try:
    pcb = pcbnew.LoadBoard(pcb_file)
    print(f"PCB loaded: {pcb.GetFileName()}")
except Exception as e: print(f"Error loading PCB: {e}"); exit()

target_layers = {'F_Cu': pcbnew.F_Cu} # MODIFIED: Single layer for simplicity with ATtiny board
slime_envs = {name: SlimeEnvironment(pcb, lid, grid_cell_size_mm=0.1) for name, lid in target_layers.items()} # MODIFIED: Finer grid for ATtiny

def sample_line_segment(start_iu, end_iu, env):
    points_with_angle, grid_points_for_drawing = [], []
    start_gx, start_gy = env.kicad_to_grid(start_iu.x, start_iu.y)
    end_gx, end_gy = env.kicad_to_grid(end_iu.x, end_iu.y)
    if start_gx is None or end_gx is None: return [], [] 
    angle_rad = math.atan2(end_iu.y - start_iu.y, end_iu.x - start_iu.x)
    grid_length = math.sqrt((end_gx - start_gx)**2 + (end_gy - start_gy)**2)
    num_samples = max(1, int(round(grid_length / 1.5))) # Sample every ~1.5 grid cells
    for i in range(num_samples + 1):
        t = i / num_samples if num_samples > 0 else 0.0
        gx = int(round(start_gx + t * (end_gx - start_gx)))
        gy = int(round(start_gy + t * (end_gy - start_gy)))
        if 0 <= gx < env.grid_width_cells and 0 <= gy < env.grid_height_cells:
            points_with_angle.append((gx, gy, angle_rad)); grid_points_for_drawing.append((gx,gy))
    if not grid_points_for_drawing and (0 <= start_gx < env.grid_width_cells and 0 <= start_gy < env.grid_height_cells):
        grid_points_for_drawing.append((start_gx, start_gy))
    if grid_points_for_drawing and len(grid_points_for_drawing) > 1 and grid_points_for_drawing[-1] != (end_gx, end_gy) and (0 <= end_gx < env.grid_width_cells and 0 <= end_gy < env.grid_height_cells):
        grid_points_for_drawing.append((end_gx,end_gy))
    return list(dict.fromkeys(points_with_angle)), list(dict.fromkeys(grid_points_for_drawing)) 

def sample_arc_segment(track_arc, env):
    points_with_angle, grid_points_for_drawing = [], []
    center_iu, start_arc_iu = track_arc.GetCenter(), track_arc.GetArcStart()
    radius_iu = math.sqrt((start_arc_iu.x - center_iu.x)**2 + (start_arc_iu.y - center_iu.y)**2)
    if radius_iu < 1e-9: return [], []
    start_angle_deg_kicad, sweep_angle_deg_kicad = track_arc.GetArcAngleStart()/10.0, track_arc.GetAngle()/10.0
    arc_len_iu = abs(math.radians(sweep_angle_deg_kicad) * radius_iu)
    num_samples = max(2, int(round((arc_len_iu / env.grid_cell_size_nm) / 1.5))) # Sample ~1.5 grid cells
    for i in range(num_samples + 1):
        fr = i / num_samples if num_samples > 0 else 0.0
        curr_deg = start_angle_deg_kicad + (fr * sweep_angle_deg_kicad)
        k_x, k_y = center_iu.x + radius_iu * math.cos(math.radians(curr_deg)), center_iu.y + radius_iu * math.sin(math.radians(curr_deg))
        gx, gy = env.kicad_to_grid(int(round(k_x)), int(round(k_y)))
        if gx is not None and 0 <= gx < env.grid_width_cells and 0 <= gy < env.grid_height_cells:
            points_with_angle.append((gx, gy, math.nan)); grid_points_for_drawing.append((gx,gy))
    gx_s, gy_s = env.kicad_to_grid(start_arc_iu.x, start_arc_iu.y)
    if gx_s is not None and (not grid_points_for_drawing or grid_points_for_drawing[0]!=(gx_s,gy_s)): grid_points_for_drawing.insert(0,(gx_s,gy_s))
    gx_e, gy_e = env.kicad_to_grid(track_arc.GetArcEnd().x, track_arc.GetArcEnd().y)
    if gx_e is not None and (not grid_points_for_drawing or grid_points_for_drawing[-1]!=(gx_e,gy_e)): grid_points_for_drawing.append((gx_e,gy_e))
    return list(dict.fromkeys(points_with_angle)), list(dict.fromkeys(grid_points_for_drawing))


nets_data = []
raw_net_geometry_data = {}
print("Extracting existing trace geometries and lengths...")
board_items = list(pcb.GetTracks()) if hasattr(pcb, 'GetTracks') else []
if not board_items and hasattr(pcb, 'GetNumItems') and hasattr(pcb, 'GetItem'):
    for item_idx in range(pcb.GetNumItems()):
        item = pcb.GetItem(item_idx)
        if hasattr(item, 'GetShape') and item.GetShape() in [pcbnew.SHAPE_T_SEGMENT, pcbnew.SHAPE_T_ARC]: board_items.append(item)
        elif isinstance(item, (pcbnew.PCB_TRACK, pcbnew.PCB_ARC)): board_items.append(item)
if not board_items: print("Warning: Could not retrieve any track or arc items.")

for track_item in board_items:
    if not hasattr(track_item, 'GetNetCode'): continue
    net_code, layer_id = track_item.GetNetCode(), track_item.GetLayer()
    if net_code == 0 : continue
    layer_name_for_env = next((ln for ln, lid in target_layers.items() if lid == layer_id), None)
    if not layer_name_for_env: continue
    env = slime_envs.get(layer_name_for_env)
    if not env: continue
    key = (net_code, layer_id)
    if key not in raw_net_geometry_data: raw_net_geometry_data[key] = {'spawn_tuples': [], 'drawing_segments': [], 'total_length_nm': 0}
    shape = track_item.GetShape() if hasattr(track_item, 'GetShape') else (pcbnew.SHAPE_T_SEGMENT if isinstance(track_item, pcbnew.PCB_TRACK) else (pcbnew.SHAPE_T_ARC if isinstance(track_item, pcbnew.PCB_ARC) else None))
    s_spawn, s_draw, s_len_nm = [], [], 0
    if shape == pcbnew.SHAPE_T_SEGMENT and all(hasattr(track_item, attr) for attr in ['GetStart', 'GetEnd', 'GetLength']):
        s_spawn, s_draw = sample_line_segment(track_item.GetStart(), track_item.GetEnd(), env)
        s_len_nm = track_item.GetLength()
    elif shape == pcbnew.SHAPE_T_ARC and all(hasattr(track_item, attr) for attr in ['GetCenter', 'GetArcStart', 'GetAngle', 'GetLength']):
        s_spawn, s_draw = sample_arc_segment(track_item, env)
        s_len_nm = track_item.GetLength() 
    if s_spawn: raw_net_geometry_data[key]['spawn_tuples'].extend(s_spawn)
    if s_draw: raw_net_geometry_data[key]['drawing_segments'].append(s_draw)
    raw_net_geometry_data[key]['total_length_nm'] += s_len_nm
for key in raw_net_geometry_data: raw_net_geometry_data[key]['spawn_tuples'] = list(set(raw_net_geometry_data[key]['spawn_tuples']))

nets_processed_count, nets_to_process_limit = 0, 60 
processed_nets_summary_list, AGENT_DENSITY_PER_CM = [], 2000 # Agents per cm of trace

for net_name_bytes, net_info in pcb.GetNetsByName().items():
    net_name = net_name_bytes.decode('utf-8', 'replace') if isinstance(net_name_bytes, bytes) else str(net_name_bytes)
    if not net_name or net_info.GetNetCode() == 0: continue

    for layer_name_str, layer_id_enum in target_layers.items():
        env = slime_envs[layer_name_str]
        pad_coords_kicad = [p.GetPosition() for fp in pcb.GetFootprints() for p in fp.Pads() if p.GetNetCode() == net_info.GetNetCode() and p.IsOnLayer(layer_id_enum)]
        if not pad_coords_kicad: continue
        pad_grid_locs = sorted(list(set((gx, gy) for p_pos in pad_coords_kicad for gx, gy in [env.kicad_to_grid(p_pos.x, p_pos.y) or (None,None)] if gx is not None and 0 <= gx < env.grid_width_cells and 0 <= gy < env.grid_height_cells)))
        if not pad_grid_locs: continue
        
        trace_data = raw_net_geometry_data.get((net_info.GetNetCode(), layer_id_enum), {'spawn_tuples': [], 'drawing_segments': [], 'total_length_nm': 0})
        
        # Spawn tuples should ONLY come from actual traces for agents
        agent_spawn_tuples = trace_data['spawn_tuples'][:] # These are (gx,gy,angle) from traces
        drawing_segments_for_net = trace_data['drawing_segments'][:]
        total_length_nm_for_net = trace_data['total_length_nm']
        
        num_agents_for_this_net = 0
        if total_length_nm_for_net > 1e-3: # Only spawn if there's actual trace length
            length_cm = total_length_nm_for_net / 1e7 
            num_agents_for_this_net = max(50, int(length_cm * AGENT_DENSITY_PER_CM)) # Min 50 agents
        
        # Pheromone pre-seeding can still use pads if no traces exist for a net that has pads
        # This is for the 'all_spawn_tuples_for_pheromone_init_py' argument to Taichi class
        pheromone_init_tuples = agent_spawn_tuples[:] # Start with trace points
        existing_spawn_coords_only = set((t[0], t[1]) for t in pheromone_init_tuples)
        for pgx, pgy in pad_grid_locs:
            if (pgx, pgy) not in existing_spawn_coords_only:
                pheromone_init_tuples.append((pgx, pgy, math.nan))
        pheromone_init_tuples = sorted(list(set(pheromone_init_tuples)))
        if not pheromone_init_tuples and pad_grid_locs: pheromone_init_tuples = [(pgx,pgy, math.nan) for pgx,pgy in pad_grid_locs]


        # If num_agents is 0, this species will exist but have no agents to move.
        # It will still have a pheromone map that can be pre-seeded (e.g. on its pads).
        # The Taichi class's total_num_agents will correctly sum to only include agents for species that have them.

        nets_data.append({
            "layer_species_id": -1, "net_name_sim": f"{net_name}_{layer_name_str}", "net_code": net_info.GetNetCode(), 
            "pad_grid_locs": pad_grid_locs, 
            "agent_spawn_tuples": agent_spawn_tuples, # Spawn agents ONLY on these trace points
            "pheromone_init_tuples": pheromone_init_tuples, # For pre-seeding pheromones (traces + pads)
            "original_trace_segments_grid": drawing_segments_for_net, 
            "layer": layer_name_str, 
            "num_agents": num_agents_for_this_net
        })
        processed_nets_summary_list.append(f"Net: {net_name}_{layer_name_str}, Pads: {len(pad_grid_locs)}, AgentSpawnPts: {len(agent_spawn_tuples)}, PheromoneInitPts: {len(pheromone_init_tuples)}, Agents: {num_agents_for_this_net}, Len(nm): {total_length_nm_for_net:.0f}")
        nets_processed_count += 1
    if nets_processed_count >= nets_to_process_limit: break
    # if nets_processed_count >= nets_to_process_limit: break # This was duplicated

print("\nProcessed Nets Summary:"); [print(s) for s in processed_nets_summary_list]
if not nets_data: print("No suitable nets selected by filter for simulation."); exit()

layer_sim_instances = {}
for layer_name_str, env in slime_envs.items():
    layer_nets = [n for n in nets_data if n["layer"] == layer_name_str]
    num_species = len(layer_nets)
    if num_species == 0: print(f"No nets for layer {layer_name_str} after filtering."); continue # Check after filter
    print(f"\nPreparing sim for {layer_name_str} with {num_species} species...")
    
    num_agents_list = []
    # This list will store spawn tuples for EACH species in THIS layer simulation for pheromone pre-seeding
    all_spawn_tuples_for_pheromone_init_this_layer = [] 
    
    for i, net_d in enumerate(layer_nets): 
        net_d["layer_species_id"] = i 
        num_agents_list.append(net_d["num_agents"])
        all_spawn_tuples_for_pheromone_init_this_layer.append(net_d["pheromone_init_tuples"])


    max_spawns_for_agents = 0 # Max number of AGENT spawn points for any species
    if layer_nets:
        agent_spawn_counts = [len(n["agent_spawn_tuples"]) for n in layer_nets if n["agent_spawn_tuples"]]
        if agent_spawn_counts: max_spawns_for_agents = max(agent_spawn_counts)
    if max_spawns_for_agents == 0: max_spawns_for_agents = 1 # Must be at least 1 for array shape
    
    spawn_coords = np.zeros((num_species, max_spawns_for_agents, 2), dtype=np.int32)
    spawn_angles = np.full((num_species, max_spawns_for_agents), math.nan, dtype=np.float32)
    num_effective_agent_spawns = np.zeros(num_species, dtype=np.int32) # How many actual agent spawn points for this species
    pad_locs_map = np.zeros((num_species, env.grid_width_cells, env.grid_height_cells), dtype=np.uint8)
    
    for i, net_d in enumerate(layer_nets):
        s_id = net_d["layer_species_id"]
        
        # Agent spawn points come from "agent_spawn_tuples" (only traces)
        agent_sp_tuples = net_d["agent_spawn_tuples"]
        num_effective_agent_spawns[s_id] = len(agent_sp_tuples) if agent_sp_tuples else 0
        
        if agent_sp_tuples:
            for idx, (gx, gy, angle) in enumerate(agent_sp_tuples):
                if idx < max_spawns_for_agents: 
                    spawn_coords[s_id, idx] = [gx,gy]
                    spawn_angles[s_id, idx] = angle
        elif max_spawns_for_agents > 0 and net_d["num_agents"] > 0 : # If this species IS supposed to have agents but had no trace points
            # This case should ideally be handled by num_agents being 0 if no trace.
            # If num_agents > 0 but no trace spawn points, spawn at a default location.
            spawn_coords[s_id,0] = [env.grid_width_cells//2, env.grid_height_cells//2]
            spawn_angles[s_id,0] = math.nan
            num_effective_agent_spawns[s_id] = 1 # At least one spawn point if agents > 0
            print(f"Warning: Net {net_d['net_name_sim']} has {net_d['num_agents']} agents but no trace spawn points. Spawning at center.")


        for gx, gy in net_d["pad_grid_locs"]: # For food map
            if 0 <= gx < env.grid_width_cells and 0 <= gy < env.grid_height_cells: 
                pad_locs_map[s_id, gx, gy] = 1
    
    sim_settings = {
        "num_species": num_species, 
        "num_agents_per_species_list": num_agents_list,
        "move_speed": 0.3, "turn_speed": 0.5, "turn_speed_repulsive": 0.9,
        "sensor_angle_deg": 20.0, "sensor_dist_cells": 7.0, 
        "deposit_amount": 0.2, "decay_factor": 0.975, "diffuse_factor": 0.025, 
        "delta_time": 1.0, "food_emit_strength": 1.0, "repulsion_threshold": 0.15,
        "attraction_random_steer_strength": 0.005,
        "initial_pheromone_deposit": 0.85 
    }
    sim = SlimeSimulationTaichi(sim_settings, (env.grid_width_cells, env.grid_height_cells), env.grid, pad_locs_map, 
                                spawn_coords, spawn_angles, num_effective_agent_spawns,
                                all_spawn_tuples_for_pheromone_init_this_layer) 
    sim.python_side_net_data = layer_nets 
    layer_sim_instances[layer_name_str] = sim
if not layer_sim_instances: print("No simulations initialized."); exit()

# ... (create_species_colormap and hex_to_uint32 functions are the same)
def create_species_colormap(num_species):
    base_colors = ['#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
                   '#FFA500', '#800080', '#008000', '#800000', '#008080', '#000080',
                   '#FFC0CB', '#A52A2A', '#7FFFD4', '#FFD700', '#4B0082', '#FF1493']
    num_base_colors = len(base_colors)
    final_colors = []
    for i in range(num_species):
        color_hex = base_colors[i % num_base_colors]
        if i >= num_base_colors:
            h_val = i * 15; h_val = h_val % 360
            try:
                r_orig = int(color_hex[1:3], 16); g_orig = int(color_hex[3:5], 16); b_orig = int(color_hex[5:7], 16)
                r_new = (r_orig + h_val // 3) % 256; g_new = (g_orig + h_val // 2) % 256; b_new = (b_orig + h_val ) % 256
                color_hex = f'#{r_new:02x}{g_new:02x}{b_new:02x}'
            except: pass
        final_colors.append(color_hex)
    return final_colors

def hex_to_uint32(hex_color):
    hex_color = hex_color.lstrip('#')
    if len(hex_color) != 6: return 0xFFFFFF 
    try:
        r = int(hex_color[0:2], 16); g = int(hex_color[2:4], 16); b = int(hex_color[4:6], 16)
        return (r << 16) | (g << 8) | b
    except ValueError: return 0xFFFFFF


layer_guis, layer_color_maps_uint32, layer_paused, layer_step_counters = {}, {}, {}, {}
for layer_name, sim_gui_instance in layer_sim_instances.items(): 
    res_w, res_h = sim_gui_instance.grid_width, sim_gui_instance.grid_height
    if res_w <= 0 or res_h <= 0: continue
    gui = ti.GUI(f"Slime - {layer_name}", res=(res_w, res_h), background_color=0xFFFFFF)
    layer_guis[layer_name], layer_paused[layer_name], layer_step_counters[layer_name] = gui, False, 0
    if sim_gui_instance.num_species > 0: # Only create colormap if there are species
        colors_hex = create_species_colormap(sim_gui_instance.num_species)
        layer_color_maps_uint32[layer_name] = [hex_to_uint32(c) for c in colors_hex]
    else:
        layer_color_maps_uint32[layer_name] = []


simulation_running, global_step_num, update_plot_every_n_steps = True, 0, 10 # Update GUI less often

# ti.profiler.clear_kernel_profiler_info() # Uncomment for profiling
while simulation_running:
    active_guis_this_frame = False
    glob_pause, glob_restart, glob_exit = False, False, False
    
    for layer_name_event_source, gui_event_source in layer_guis.items():
        if gui_event_source and gui_event_source.running:
            active_guis_this_frame = True 
            for e in gui_event_source.get_events(ti.GUI.PRESS):
                if e.type == ti.GUI.PRESS:
                    if e.key == 'a': glob_pause = True
                    elif e.key == 's': glob_restart = True
                    elif e.key in ['d', ti.GUI.ESCAPE]: glob_exit = True
    
    if glob_exit: simulation_running = False; print("Exit All pressed.")
    if glob_restart: print("Restart All pressed.")
    if glob_pause: print("Pause/Play All pressed.")
    
    for layer_name, sim_obj in layer_sim_instances.items():
        gui = layer_guis.get(layer_name)
        if not (gui and gui.running): 
            if layer_guis.get(layer_name) is not None: layer_guis[layer_name] = None 
            continue
        if glob_exit: gui.running = False; continue # Close this GUI if global exit
        if glob_restart: sim_obj.reinitialize_simulation_state(); layer_step_counters[layer_name] = 0; layer_paused[layer_name] = False
        if glob_pause: layer_paused[layer_name] = not layer_paused[layer_name] # Toggle pause for this layer
        
        if not layer_paused[layer_name]:
            sim_obj.step()
            layer_step_counters[layer_name] += 1

        if layer_step_counters[layer_name] % update_plot_every_n_steps == 0 or layer_paused[layer_name]:
            agents_pos, _, agents_species = sim_obj.get_agent_data_for_plot()
            if agents_pos.size == 0 and sim_obj.total_num_agents > 0 : # If agents exist but to_numpy returned empty (can happen if total_num_agents just became 0)
                # This check might be redundant if get_agent_data_for_plot handles it
                gui.show()
                continue
            elif sim_obj.total_num_agents == 0: # No agents to draw
                gui.show()
                continue

            
            norm_f = np.array([gui.res[0], gui.res[1]], dtype=np.float32); norm_f[norm_f==0]=1.0
            agents_norm_pos = np.column_stack((agents_pos[:,0]/norm_f[0], 1.0-(agents_pos[:,1]/norm_f[1])))
            
            colors_map = layer_color_maps_uint32.get(layer_name, []) # Use .get for safety
            agent_cols = np.full(len(agents_species), 0x808080, dtype=np.uint32) # Default grey
            if colors_map and sim_obj.num_species > 0:
                clipped_agent_species = np.clip(agents_species, 0, len(colors_map) - 1)
                agent_cols = np.array(colors_map)[clipped_agent_species]
            
            # Draw Original Traces
            if hasattr(sim_obj, 'python_side_net_data'):
                for net_data_item in sim_obj.python_side_net_data:
                    species_color_for_trace = 0xCCCCCC # Default light grey
                    if colors_map and sim_obj.num_species > 0 and net_data_item["layer_species_id"] < len(colors_map):
                         species_color_for_trace = colors_map[net_data_item["layer_species_id"]]
                    
                    for segment_grid_points in net_data_item.get("original_trace_segments_grid", []):
                        if len(segment_grid_points) >= 2:
                            seg_np = np.array(segment_grid_points, dtype=np.float32)
                            seg_norm = np.column_stack((seg_np[:,0]/norm_f[0], 1.0-(seg_np[:,1]/norm_f[1])))
                            gui.lines(begin=seg_norm[:-1], end=seg_norm[1:], radius=0.7, color=species_color_for_trace)

            # Draw Pads
            pad_map = sim_obj.pad_locations_map_ti.to_numpy()
            for s_idx in range(sim_obj.num_species):
                pad_gx, pad_gy = np.where(pad_map[s_idx] == 1) 
                if len(pad_gx) > 0:
                    pad_norm = np.column_stack((pad_gx/norm_f[0], 1.0-(pad_gy/norm_f[1])))
                    pad_col = colors_map[s_idx % len(colors_map)] if colors_map and sim_obj.num_species > 0 else 0x333333
                    gui.circles(pad_norm, radius=3, color=pad_col) # MODIFIED: Smaller pad radius (was 8, then 6)

            # Draw Agents
            valid_idx = (agents_norm_pos[:,0]>=0)&(agents_norm_pos[:,0]<1.0)&(agents_norm_pos[:,1]>=0)&(agents_norm_pos[:,1]<1.0)
            if np.any(valid_idx): gui.circles(agents_norm_pos[valid_idx],radius=1.0,color=agent_cols[valid_idx])
            
            status = "PAUSED" if layer_paused[layer_name] else ""
            gui.text(f"S:{layer_step_counters[layer_name]} {status}",(0.01,0.98),16,0x0); gui.text("A:Pa/Pl S:Rst D/ESC:Exit",(0.01,0.94),14,0x0)
            gui.show()

    if not active_guis_this_frame and global_step_num > 10: 
        print("All GUI windows have been closed. Terminating simulation.")
        simulation_running = False
    
    global_step_num += 1

# ti.profiler.print_kernel_profiler_info() 
print("Simulation complete.")