import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

def generate_geometry(nx, ny, nz):
    """
    Генерирует 6-связную воксельную оболочку (пленку).
    Устраняет диагональные разрывы, заполняя перепады высот по оси Z.
    """
    geometry = np.zeros((nx, ny, nz), dtype=bool)
    H = np.zeros((nx, ny), dtype=int)
    
    # 1. Вычисляем базовую карту высот (2.5D поверхность)
    for x in range(nx):
        for y in range(ny):
            H[x, y] = int(4 + 3 * np.sin(x * 0.5) + 2 * np.cos(y * 0.5))
            
    # 2. Устраняем разрывы (Gap Filling) для обеспечения 6-way связности
    for x in range(nx):
        for y in range(ny):
            z_curr = H[x, y]
            if 0 <= z_curr < nz:
                geometry[x, y, z_curr] = True
                
            # Связываем с соседом позади по оси X
            if x > 0:
                z_prev = H[x-1, y]
                z_start, z_end = min(z_curr, z_prev), max(z_curr, z_prev)
                # Строим вертикальную стенку между перепадами высот
                for z in range(z_start, z_end + 1):
                    if 0 <= z < nz: geometry[x, y, z] = True
                    
            # Связываем с соседом позади по оси Y
            if y > 0:
                z_prev = H[x, y-1]
                z_start, z_end = min(z_curr, z_prev), max(z_curr, z_prev)
                # Строим вертикальную стенку между перепадами высот
                for z in range(z_start, z_end + 1):
                    if 0 <= z < nz: geometry[x, y, z] = True
                    
    return geometry

def simulate_3d_wave(num_iterations):
    """
    Симулирует распространение волны по геометрии.
    Возвращает геометрию, списки состояний и сгенерированные маски для каждого шага.
    """
    nx, ny, nz = 12, 12, 12
    geometry = generate_geometry(nx, ny, nz)

    steps_data = []
    visited = np.zeros_like(geometry)
    wave = np.zeros_like(geometry)
    
    # Адаптивный поиск Seed (стартовой точки) в центре (6, 6)
    valid_zs = np.where(geometry[6, 6, :])[0]
    if len(valid_zs) > 0:
        seed_z = valid_zs[0] # Берем самый нижний воксель оболочки в этой колонке
        wave[6, 6, seed_z] = True
    
    for step in range(num_iterations):
        # 1. Собираем payloads (генерация 16-битных пакетов)
        current_payloads = []
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if wave[x, y, z]:
                        mask = [False] * 6
                        # 0: +X, 1: -X, 2: +Y, 3: -Y, 4: +Z, 5: -Z
                        if x+1 < nx and geometry[x+1, y, z] and not visited[x+1, y, z] and not wave[x+1, y, z]: mask[0] = True
                        if x-1 >= 0 and geometry[x-1, y, z] and not visited[x-1, y, z] and not wave[x-1, y, z]: mask[1] = True
                        if y+1 < ny and geometry[x, y+1, z] and not visited[x, y+1, z] and not wave[x, y+1, z]: mask[2] = True
                        if y-1 >= 0 and geometry[x, y-1, z] and not visited[x, y-1, z] and not wave[x, y-1, z]: mask[3] = True
                        if z+1 < nz and geometry[x, y, z+1] and not visited[x, y, z+1] and not wave[x, y, z+1]: mask[4] = True
                        if z-1 >= 0 and geometry[x, y, z-1] and not visited[x, y, z-1] and not wave[x, y, z-1]: mask[5] = True
                        current_payloads.append(mask)
        
        steps_data.append((geometry.copy(), visited.copy(), wave.copy(), current_payloads))
        
        # 2. Переход автомата (вычисление новой волны)
        if step < num_iterations - 1:
            visited = visited | wave
            new_wave = np.zeros_like(geometry)
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        if wave[x, y, z]:
                            neighbors = [(x+1, y, z), (x-1, y, z), 
                                         (x, y+1, z), (x, y-1, z), 
                                         (x, y, z+1), (x, y, z-1)]
                            for nx_i, ny_i, nz_i in neighbors:
                                if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                                    if geometry[nx_i, ny_i, nz_i] and not visited[nx_i, ny_i, nz_i]:
                                        new_wave[nx_i, ny_i, nz_i] = True
            wave = new_wave.copy()
            
    return steps_data

def plot_infographics_separate(num_iterations):
    """Генерирует отдельные изображения для каждой итерации с динамическим масштабированием."""
    steps_data = simulate_3d_wave(num_iterations)
    
    colors_dict = {
        'geometry': '#b8e0ed',   
        'visited':  '#3a637c',   
        'wave':     '#ff4c4c'    
    }
    
    tube_faint = {'color': '#d9ebf2', 'thick': 0.04} 
    tube_idle =  {'color': '#888888', 'thick': 0.08} 
    tube_active= {'color': '#ffcc00', 'thick': 0.12} 
    
    voxel_size = 0.40 
    offset = (1.0 - voxel_size) / 2.0
    tube_length = 1.0 - voxel_size 

    cumulative_payloads = 0

    for i, (geom, visited, wave, payloads) in enumerate(steps_data):
        fig = plt.figure(figsize=(10, 12)) 
        gs = gridspec.GridSpec(2, 1, height_ratios=[2.5, 1.5]) 
        
        # ==========================================
        # 1. 3D PANEL RENDER
        # ==========================================
        ax3d = fig.add_subplot(gs[0], projection='3d')
        nx, ny, nz = geom.shape
        
        x_vals, y_vals, z_vals, dx_vals, dy_vals, dz_vals, color_vals = [], [], [], [], [], [], []

        def add_box(x, y, z, dx, dy, dz, color):
            x_vals.append(x); y_vals.append(y); z_vals.append(z)
            dx_vals.append(dx); dy_vals.append(dy); dz_vals.append(dz)
            color_vals.append(color)

        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if not geom[x, y, z]: continue
                    
                    c = colors_dict['visited'] if visited[x, y, z] else \
                        colors_dict['wave'] if wave[x, y, z] else colors_dict['geometry']
                    
                    add_box(x + offset, y + offset, z + offset, voxel_size, voxel_size, voxel_size, c)

                    A_wave, A_vis = wave[x, y, z], visited[x, y, z]
                    A_unvis = not A_wave and not A_vis
                    
                    def process_connection(axis_offset, bit_forward, bit_backward):
                        dx_c, dy_c, dz_c = axis_offset
                        nx_i, ny_i, nz_i = x + dx_c, y + dy_c, z + dz_c
                        
                        if nx_i < nx and ny_i < ny and nz_i < nz and geom[nx_i, ny_i, nz_i]:
                            B_wave, B_vis = wave[nx_i, ny_i, nz_i], visited[nx_i, ny_i, nz_i]
                            B_unvis = not B_wave and not B_vis
                            
                            is_active, label = False, ""
                            if A_wave and B_unvis:
                                is_active, label = True, str(bit_forward)
                            elif B_wave and A_unvis:
                                is_active, label = True, str(bit_backward)
                            
                            if is_active:
                                style = tube_active
                            elif (A_vis and B_vis) or (A_wave and B_vis) or (B_wave and A_vis):
                                style = tube_idle
                            else:
                                style = tube_faint

                            t_off = 0.5 - (style['thick'] / 2.0)
                            sz_x = tube_length if dx_c else style['thick']
                            sz_y = tube_length if dy_c else style['thick']
                            sz_z = tube_length if dz_c else style['thick']
                            
                            px = x + offset + voxel_size if dx_c else x + t_off
                            py = y + offset + voxel_size if dy_c else y + t_off
                            pz = z + offset + voxel_size if dz_c else z + t_off
                            
                            add_box(px, py, pz, sz_x, sz_y, sz_z, style['color'])
                            
                            if is_active:
                                text_pos_x = px + sz_x/2
                                text_pos_y = py + sz_y/2
                                text_pos_z = pz + sz_z/2 + 0.3
                                ax3d.text(text_pos_x, text_pos_y, text_pos_z, label, 
                                          color='black', fontsize=6, weight='bold', 
                                          ha='center', va='center')

                    process_connection((1, 0, 0), 0, 1) # +X
                    process_connection((0, 1, 0), 2, 3) # +Y
                    process_connection((0, 0, 1), 4, 5) # +Z

        if x_vals:
            ax3d.bar3d(x_vals, y_vals, z_vals, dx_vals, dy_vals, dz_vals, 
                       color=color_vals, edgecolor='black', linewidth=0.15, alpha=1.0)

        ax3d.view_init(elev=35, azim=-45)
        ax3d.set_axis_off()
        ax3d.set_title(f'Iteration {i}', fontsize=18, pad=-10, fontweight='bold')
        ax3d.set_xlim([0, nx]); ax3d.set_ylim([0, ny]); ax3d.set_zlim([0, nz])

        # ==========================================
        # 2. 2D PANEL (MASKS & BITSTREAM)
        # ==========================================
        ax2d = fig.add_subplot(gs[1])
        ax2d.set_xlim(0, 10)
        ax2d.set_ylim(0, 7)
        ax2d.axis('off')

        num_payloads = len(payloads)
        
        # --- A) DYNAMIC SCALING LOGIC FOR MASKS ---
        if num_payloads > 0:
            k = max(1, int(np.ceil(np.sqrt(num_payloads / 15.0))))
        else:
            k = 1
            
        scale = 1.0 / k
        cols_count = 3 * k

        ax2d.text(5, 6.5, f"Payloads: {num_payloads} generated (Scale: {scale:.2f}x)", ha='center', fontsize=12, color='#333333', fontweight='bold')
        
        base_col_spacing = 3.1
        base_row_spacing = 0.75
        base_dens_w = 1.2
        base_dens_h = 0.45
        base_bit_w = 0.25
        base_bit_gap = 0.03
        
        font_dens = max(3, int(9 * scale))
        font_bit = max(3, int(8 * scale))
        lw_active = 1.2 * scale
        lw_idle = 0.5 * scale
        
        for idx, mask in enumerate(payloads):
            col = idx % cols_count
            row = idx // cols_count
            
            start_x = 0.5 + col * (base_col_spacing * scale)
            start_y = 5.5 - row * (base_row_spacing * scale)
            
            dens_w = base_dens_w * scale
            dens_h = base_dens_h * scale
            
            rect_dens = patches.Rectangle((start_x, start_y), dens_w, dens_h, facecolor='#e0e0e0', edgecolor='gray', linewidth=lw_idle)
            ax2d.add_patch(rect_dens)
            
            if scale >= 0.25:
                ax2d.text(start_x + dens_w/2, start_y + dens_h/2, "Density", ha='center', va='center', fontsize=font_dens, color='#555555')
            
            bit_w = base_bit_w * scale
            bit_gap = base_bit_gap * scale
            bit_start_x = start_x + dens_w + (0.05 * scale)
            
            for b_idx in range(6):
                is_active = mask[b_idx]
                b_color = tube_active['color'] if is_active else 'white'
                b_lw = lw_active if is_active else lw_idle
                
                rect_bit = patches.Rectangle((bit_start_x + b_idx*(bit_w+bit_gap), start_y), bit_w, dens_h, 
                                             facecolor=b_color, edgecolor='black', linewidth=b_lw)
                ax2d.add_patch(rect_bit)
                
                if scale >= 0.25:
                    fw = 'bold' if is_active else 'normal'
                    ax2d.text(bit_start_x + b_idx*(bit_w+bit_gap) + bit_w/2, start_y + dens_h/2, str(b_idx), 
                              ha='center', va='center', fontsize=font_bit, fontweight=fw)

        # --- B) DYNAMIC SCALING LOGIC FOR BITSTREAM ---
        added_payloads = len(payloads)
        cumulative_payloads += added_payloads
        
        added_bytes = added_payloads * 2
        total_bytes = cumulative_payloads * 2
        
        bs_title = f"Bitstream Queue (Total: {total_bytes} Bytes | +{added_bytes} Bytes this step)"
        ax2d.text(5, 2.3, bs_title, ha='center', fontsize=11, color='#333333', fontweight='bold')
        
        base_bs_capacity = 66
        if cumulative_payloads > 0:
            k_bs = max(1, int(np.ceil(np.sqrt(cumulative_payloads / base_bs_capacity))))
        else:
            k_bs = 1
            
        scale_bs = 1.0 / k_bs
        cols_count_bs = int(22 * k_bs)
        
        sq_size = 0.35 * scale_bs
        bs_gap = 0.05 * scale_bs
        bs_start_x = 0.5
        bs_start_y = 1.8 
        
        for p in range(cumulative_payloads):
            r = p // cols_count_bs 
            c = p % cols_count_bs
            
            is_current_batch = p >= (cumulative_payloads - added_payloads)
            sq_color = colors_dict['wave'] if is_current_batch else colors_dict['visited']
            
            rect = patches.Rectangle((bs_start_x + c*(sq_size+bs_gap), bs_start_y - r*(sq_size+bs_gap*1.5) - sq_size), 
                                     sq_size, sq_size, facecolor=sq_color, edgecolor='white', linewidth=0.5*scale_bs)
            ax2d.add_patch(rect)

        plt.tight_layout()
        filename = f'waveca_iter_{i}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig) 
        print(f"Saved: {filename} (Total Data: {total_bytes} B, Bitstream Scale: {scale_bs:.2f}x)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate WaveCA infographics with dynamic scaling.")
    parser.add_argument("-i", "--iterations", type=int, default=4, help="Number of iterations to simulate and plot (default: 4).")
    args = parser.parse_args()
    
    print(f"Starting simulation for {args.iterations} iterations...")
    plot_infographics_separate(args.iterations)
    print("Generation of individual iteration frames completed!")