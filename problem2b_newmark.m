% problem2b_newmark_fixed.m
% Fully corrected runnable script for Problem 2(b):
% - Newmark constant-average acceleration (beta=1/4, gamma=1/2)
% - Rayleigh damping C = alpha*M + beta*K
% - Unit step force in DOF 3
% - Modal analytic response using SDOF step-response (Meirovitch eq (e) form)
% - Saves CSV and PNG plots
%
% Save as problem2b_newmark_fixed.m and run in MATLAB.

clear; close all; clc;

%% --------------------------
%  Input: M, K (from your sheet)
%  Replace the matrices below with the ones in your printed sheet if needed.
%% --------------------------
M = [0.22, -0.01, 0.0;
     -0.01, 0.23, -0.02;
      0.0, -0.02, 0.42];

K = [ 2.0, -1.0,  0.0;
     -1.0,  3.0, -2.0;
      0.0, -2.0,  2.0];

% Rayleigh damping coefficients (given in Problem 2)
alpha = 0.2;
beta_r = 0.01;
C = alpha*M + beta_r*K;

% Force vector: unit step in DOF 3
R = [0; 0; 1];

% Initial conditions
x0 = zeros(3,1);
v0 = zeros(3,1);

%% --------------------------
% Eigenanalysis (generalized) to pick time step and for modal decomposition
%% --------------------------
[Vecs, D] = eig(K, M);          % generalized eigenproblem K phi = lambda M phi
omega2_all = real(diag(D));
% guard negative small roundoff
omega2_all(omega2_all < 0) = 0;
omega_all = sqrt(omega2_all);
freq_all = omega_all / (2*pi);

% sort ascending
[freq_sorted, I] = sort(freq_all);
omega_sorted = omega_all(I);
Phi = real(Vecs(:, I));        % modal vectors columns correspond to sorted modes

% Print eigen info
fprintf('Eigenvalues / natural freqs (Hz):\n');
for i = 1:length(omega_sorted)
    fprintf('  mode %d: omega=%.6g rad/s, f=%.6g Hz\n', i, omega_sorted(i), freq_sorted(i));
end

% choose time step h guided by highest frequency:
fmax = max(freq_sorted);
if fmax == 0
    error('All eigenfrequencies are zero -- check K/M matrices.');
end
Tmin = 1 / fmax;
h = Tmin / 50;      % conservative choice: 50 samples per shortest period
fprintf('\nChosen time step: h = %g s  (Tmin=%g s, fmax=%g Hz)\n', h, Tmin, fmax);

% simulation time (adjustable)
sim_time = 60;          % seconds; long enough to see transient -> steady behavior
t = 0 : h : sim_time;
nt = length(t);
fprintf('Number of time steps: %d (t from %.3g to %.3g s)\n\n', nt, t(1), t(end));

%% --------------------------
% Newmark parameters (constant-average acceleration)
%% --------------------------
beta_nm = 1/4; gamma_nm = 1/2;

a0 = 1/(beta_nm*h^2);
a1 = gamma_nm/(beta_nm*h);
a2 = 1/(beta_nm*h);
a3 = 1/(2*beta_nm) - 1;
a4 = gamma_nm/beta_nm - 1;
a5 = h*(gamma_nm/(2*beta_nm) - 1);

Keff = K + a0*M + a1*C;

% small check: ensure Keff is well-conditioned
if rcond(Keff) < 1e-12
    warning('Effective stiffness Keff is nearly singular (rcond=%g). Check inputs.', rcond(Keff));
end

%% --------------------------
% Allocate arrays and initial acceleration
%% --------------------------
x = zeros(3, nt);    % store physical displacement (each column a time step)
v = zeros(3, nt);    % velocity
acc = zeros(3, nt);  % acceleration

x(:,1) = x0;
v(:,1) = v0;
% initial acceleration from equilibrium at t=0: M a0 = R(0) - C v0 - K x0
acc(:,1) = M \ (R - C*v(:,1) - K*x(:,1));

%% --------------------------
% Newmark time stepping (implicit)
%% --------------------------
% Pre-factorization for speed
[Lk, Uk, Pk] = lu(Keff);  % use LU to solve repeatedly: Keff \ rhs -> Uk\(Lk\(Pk*rhs))

for n = 1:(nt-1)
    Fnp1 = R;  % unit step (constant)
    rhs = Fnp1 + M*( a0*x(:,n) + a2*v(:,n) + a3*acc(:,n) ) + ...
                     C*( a1*x(:,n) + a4*v(:,n) + a5*acc(:,n) );
    % solve Keff * x_{n+1} = rhs using LU factors
    y = Lk \ (Pk * rhs);
    xnp1 = Uk \ y;
    accnp1 = a0*(xnp1 - x(:,n)) - a2*v(:,n) - a3*acc(:,n);
    vnp1 = v(:,n) + h*( (1-gamma_nm)*acc(:,n) + gamma_nm*accnp1 );
    % store
    x(:,n+1) = xnp1;
    v(:,n+1) = vnp1;
    acc(:,n+1) = accnp1;
end

%% --------------------------
% Modal analytic response using SDOF step-response (Meirovitch eq. (e))
% Modal decoupling: compute modal coords q_i(t) for each mode
%% --------------------------
nmodes = size(Phi,2);
q_modal = zeros(nmodes, nt);  % rows: modes, columns: time

for i = 1:nmodes
    phi_i = Phi(:, i);
    m_i = phi_i' * M * phi_i;
    k_i = phi_i' * K * phi_i;
    c_i = phi_i' * C * phi_i;
    p_i = phi_i' * R;   % modal forcing amplitude (step)
    if m_i <= 0 || k_i == 0
        % skip invalid
        continue;
    end
    wn = sqrt(k_i / m_i);
    if wn == 0
        continue;
    end
    zeta = c_i / (2 * m_i * wn);
    wd = wn * sqrt(max(0, 1 - zeta^2));
    Qinf = p_i / k_i;   % steady-state modal displacement for a step
    
    % compute q_i(t) robustly for the three damping regimes
    if zeta < 1 - 1e-8
        % underdamped: use textbook formula form consistent with eq(e)
        % phi0 chosen so that sin(wd t + phi0) form matches initial condition
        phi0 = atan2(sqrt(1 - zeta^2), zeta);
        term = (1 ./ sqrt(1 - zeta^2)) .* exp(-zeta * wn * t) .* sin(wd * t + phi0);
        q_modal(i, :) = Qinf * (1 - term);
    elseif abs(zeta - 1) <= 1e-8
        % critically damped
        q_modal(i, :) = Qinf * (1 - (1 + wn * t) .* exp(-wn * t));
    else
        % overdamped - monotonic approach; use decaying exponent fallback
        % (safe approximate form)
        q_modal(i, :) = Qinf * (1 - exp(-wn * t));
    end
end

% Reconstruct analytic physical response x_an(t) = Phi * q_modal
x_analytic = Phi * q_modal;   % size 3 x nt

%% --------------------------
% Safety check: sizes must match
%% --------------------------
% Ensure t is row (1 x nt) and x, x_analytic are (3 x nt)
t = reshape(t, 1, nt);
if ~isequal(size(x), [3, nt])
    error('Size mismatch: x is %s expected 3 x %d', mat2str(size(x)), nt);
end
if ~isequal(size(x_analytic), [3, nt])
    error('Size mismatch: x_analytic is %s expected 3 x %d', mat2str(size(x_analytic)), nt);
end

% Show sizes
fprintf('Sizes OK: t: %dx%d, x: %s, x_analytic: %s\n', size(t,1), size(t,2), mat2str(size(x)), mat2str(size(x_analytic)));

%% --------------------------
% Write CSV: ensure column vectors and same length
%% --------------------------
Tcol = t(:);           % nt x 1
u1_new = x(1, :)';
u2_new = x(2, :)';
u3_new = x(3, :)';
u1_ana = x_analytic(1, :)';
u2_ana = x_analytic(2, :)';
u3_ana = x_analytic(3, :)';

% assert equal lengths
len = numel(Tcol);
if ~all([numel(u1_new), numel(u2_new), numel(u3_new), numel(u1_ana), numel(u2_ana), numel(u3_ana)] == len)
    error('Length mismatch detected before table creation.');
end

outtable = table(Tcol, u1_new, u2_new, u3_new, u1_ana, u2_ana, u3_ana, ...
    'VariableNames', {'t','u1_newmark','u2_newmark','u3_newmark','u1_analytic','u2_analytic','u3_analytic'});
writetable(outtable, 'problem2b_time_history.csv');
fprintf('Saved CSV: problem2b_time_history.csv (%d rows)\n', len);

%% --------------------------
% Save plots
%% --------------------------
% plot DOF1
fig1 = figure('Visible','off');
plot(t, x(1,:), 'b-', 'LineWidth', 1.4); hold on;
plot(t, x_analytic(1,:), '--r', 'LineWidth', 1.1);
xlabel('Time (s)','Interpreter','none'); ylabel('x_1(t)'); title('DOF 1: Newmark vs Analytic');
grid on; legend('Newmark','Analytic');
saveas(fig1, 'problem2b_dof1.png');

% plot DOF2
fig2 = figure('Visible','off');
plot(t, x(2,:), 'b-', 'LineWidth', 1.4); hold on;
plot(t, x_analytic(2,:), '--r', 'LineWidth', 1.1);
xlabel('Time (s)'); ylabel('x_2(t)'); title('DOF 2: Newmark vs Analytic');
grid on; legend('Newmark','Analytic');
saveas(fig2, 'problem2b_dof2.png');

% plot DOF3
fig3 = figure('Visible','off');
plot(t, x(3,:), 'b-', 'LineWidth', 1.4); hold on;
plot(t, x_analytic(3,:), '--r', 'LineWidth', 1.1);
xlabel('Time (s)'); ylabel('x_3(t)'); title('DOF 3: Newmark vs Analytic');
grid on; legend('Newmark','Analytic');
saveas(fig3, 'problem2b_dof3.png');

% combined Newmark
fig4 = figure('Visible','off');
plot(t, x(1,:), 'b-'); hold on;
plot(t, x(2,:), 'g-');
plot(t, x(3,:), 'm-');
xlabel('Time (s)'); ylabel('x(t)'); title('All DOFs (Newmark)');
grid on; legend('x1','x2','x3');
saveas(fig4, 'problem2b_all_newmark.png');

fprintf('Saved PNGs: problem2b_dof1.png, problem2b_dof2.png, problem2b_dof3.png, problem2b_all_newmark.png\n');

%% --------------------------
% Print modal summary (mass, stiffness, damping, damping ratio, modal force)
%% --------------------------
fprintf('\nModal summary:\n');
fprintf('mode | omega(rad/s) | freq(Hz) | m_i      | k_i      | c_i      | zeta      | p_i\n');
for i = 1:nmodes
    phi_i = Phi(:, i);
    m_i = phi_i' * M * phi_i;
    k_i = phi_i' * K * phi_i;
    c_i = phi_i' * C * phi_i;
    p_i = phi_i' * R;
    wn = sqrt(k_i / m_i);
    zeta = c_i / (2 * m_i * wn);
    fprintf('%4d | %12.6g | %8.6g | %8.6g | %8.6g | %8.6g | %8.6g | %8.6g\n', ...
        i, wn, wn/(2*pi), m_i, k_i, c_i, zeta, p_i);
end

fprintf('\nDone. Files saved in current folder.\n');
