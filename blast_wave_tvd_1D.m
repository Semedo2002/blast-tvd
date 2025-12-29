%% fvm 1D Euler Blast Wave Simulation with tvd


clear; clc; close all;

%% PARAMS & MESH
fprintf('Initializing Simulation Parameters...\n');

% ---Config---
L = 1.0;
N = 800;
dx = L / N;
x = linspace(dx/2, L-dx/2, N);

% --- Gas---
gamma = 1.4;

% --- time step---
CFL = 0.4;
t_final = 0.012;
time = 0;

% ---ICs---
rho = zeros(1, N);
u   = zeros(1, N);
p   = zeros(1, N);

mask_left = x <= 0.1;
mask_right = ~mask_left;

% Left
rho(mask_left) = 1.0;
u(mask_left)   = 0.0;
p(mask_left)   = 1000.0; 

% Right
rho(mask_right) = 0.125;
u(mask_right)   = 0.0;
p(mask_right)   = 0.1;

E = p ./ (gamma - 1) + 0.5 .* rho .* u.^2;
U_state = [rho; rho.*u; E];

figure('Name', 'Real-Time Solver Monitor', 'Color', 'w');
hPlot = plot(x, p, 'k-', 'LineWidth', 1.5);
title('Initial Pressure Distribution');
xlabel('x (m)'); ylabel('Pressure (Pa)');
grid on;
ylim([-10, 1100]); 
drawnow;

fprintf('Grid generated: %d cells. Initial Blast applied.\n', N);

%% SOLVER
fprintf('Starting Robust Solver Loop (Van Leer Limiter)...\n');
psi = @(r) (r + abs(r)) ./ (1 + abs(r)); 

iter = 0;
while time < t_final
    
    % --- time step---
    rho = U_state(1, :);
    mom = U_state(2, :);
    E_vol = U_state(3, :);
    
    u = mom ./ rho;
    p = (gamma - 1) * (E_vol - 0.5 * rho .* u.^2);
    a = sqrt(gamma * max(p, 1e-6) ./ max(rho, 1e-6));
    
    max_wave_speed = max(abs(u) + a);
    dt = CFL * dx / max_wave_speed;
    
    if time + dt > t_final
        dt = t_final - time;
    end
    
    % ---recon---
    U_pad = [U_state(:,1), U_state, U_state(:,end)]; 
    
    dU_plus  = U_pad(:, 3:end)   - U_pad(:, 2:end-1); % U(i+1) - U(i)
    dU_minus = U_pad(:, 2:end-1) - U_pad(:, 1:end-2); % U(i) - U(i-1)
    
    epsilon = 1e-10; 
    r = dU_minus ./ (dU_plus + epsilon);
    
    % vl
    phi = psi(r);

    delta_i = 0.5 * phi .* dU_plus;
    
    U_L_interface = U_state + delta_i; 
    U_R_interface = U_state - delta_i; 

    U_L = U_L_interface;
    U_R = circshift(U_R_interface, [0, -1]);

    U_R(:, end) = U_state(:, end); 
    
    % ---Flux llf---
    [F_L, a_L] = compute_flux_and_speed(U_L, gamma);
    [F_R, a_R] = compute_flux_and_speed(U_R, gamma);
    
    s_max = max(a_L, a_R);
    Flux = 0.5 * (F_L + F_R) - 0.5 * s_max .* (U_R - U_L);
    F_in  = [Flux(:, 1), Flux(:, 1:end-1)]; 
    F_out = Flux;                           
    
    U_state = U_state - (dt / dx) * (F_out - F_in);

    time = time + dt;
    iter = iter + 1;
    
    if mod(iter, 50) == 0
        p_p = (gamma - 1) * (U_state(3,:) - 0.5 * U_state(2,:).^2 ./ U_state(1,:));
        
        set(hPlot, 'YData', p_p);
        title(sprintf('Time: %.5f s | Iter: %d', time, iter));
        drawnow;
    end
end

fprintf('Solver Complete.\n');

%% POST
fprintf('Generating Final Report...\n');

rho_final = U_state(1, :);
mom_final = U_state(2, :);
E_final   = U_state(3, :);
u_final   = mom_final ./ rho_final;
p_final   = (gamma - 1) * (E_final - 0.5 * rho_final .* u_final.^2);

figure('Name', 'Blast Wave Simulation Results', 'Color', 'w', 'Position', [100, 100, 800, 600]);

% Density
subplot(3, 1, 1);
plot(x, rho_final, 'b-', 'LineWidth', 1.5);
title(['Density (\rho) at t = ' num2str(time, '%.4f')]);
ylabel('Density (kg/m^3)'); grid on; xlim([0 L]);
axis auto;

% Velocity
subplot(3, 1, 2);
plot(x, u_final, 'r-', 'LineWidth', 1.5);
title('Velocity (u)');
ylabel('Velocity (m/s)'); grid on; xlim([0 L]);
axis auto;

% Pressure
subplot(3, 1, 3);
plot(x, p_final, 'k-', 'LineWidth', 1.5);
title('Pressure (P)');
ylabel('Pressure (Pa)'); xlabel('Position (m)');
grid on; xlim([0 L]);
axis auto;

fprintf('Processing complete.\n');

%% HELPER

function [F, max_speed] = compute_flux_and_speed(U, gamma)

    rho = U(1, :);
    mom = U(2, :);
    E   = U(3, :);
    rho = max(rho, 1e-6);
    
    u = mom ./ rho;
    p = (gamma - 1) * (E - 0.5 * rho .* u.^2);

    p = max(p, 1e-6);

    F = zeros(size(U));
    F(1, :) = mom;
    F(2, :) = mom .* u + p;
    F(3, :) = u .* (E + p);

    a = sqrt(gamma * p ./ rho);
    max_speed = abs(u) + a;
end