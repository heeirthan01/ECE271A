clear
clc

% Function: nlssmodel
% Inputs: x: states (x-pos;y-pos;theta)
%         u: inputs (linear velocity;steering angle)
%
% Output: f: Model output for next action 

function [f] = nlssmodel(x,u)
    dt = 0.01;
    v = u(1);
    phi = u(2);
    f = [x(1) + v*cos(x(3))*dt;
        x(2) + v*sin(x(3))*dt;
        x(3) + phi*dt];
end


function [l,lx,lu,lxx,luu] = running_cost(x,u)
    Q = diag([0.1 0.1 1]); 
    xdes = [50;25;-0];
    R = diag([8 3]); 

    l = (x-xdes)'*Q*(x-xdes) + u'*R*u;
    lx = 2*Q*(x-xdes);
    lu = 2*R*u;
    lxx = 2*Q;
    luu = 2*R;
    
end

function [bl,blx,blxx] = barrier(x)
    r = [4;4];
    x0 = [30;30];
    P = [1/(r(1)^2) 0;0 1/(r(2))^2];
    Pex = [1/(r(1)^2) 0 0;0 1/(r(2))^2 0;0 0 0];

    q1 = 9;
    q2 = 9;
    f_k = 1 - (x(1:2)-x0)'*P*(x(1:2)-x0);
    f_k_linearized = f_k_xk + grad_f_k_xk' * (x(1:2) - x_k(1:2));
    grad_f_k = [-2*P*(x(1:2)-x0);0];
    bl = q1*exp(q2*f_k);
    blx = q1*q2*exp(q2*f_k)*grad_f_k;
    blxx = q1*q2^2*exp(q2*f_k)*(grad_f_k*grad_f_k');
   
end

function [A,B] = nlss_ders(x,u) % Can add second derivatives later
    A = zeros(3,3);
    B = zeros(3,2);
    
    e = 1e-4;
    temp_x = x;
    temp_u = u;
    %FD for fx
    for i = 1:3
        plus_x = x;
        plus_x(i) = plus_x(i)+e;
        plus_state = nlssmodel(plus_x,temp_u);
        minus_x = x;
        minus_x(i) = minus_x(i) - e;
        minus_state = nlssmodel(minus_x,temp_u);
        A(:,i) = (plus_state - minus_state)/(2*e);
    end


    %FD for fu
    for i = 1:2
        plus_u = u;
        plus_u(i) = plus_u(i)+e;
        plus_state = nlssmodel(temp_x,plus_u);
        minus_u = u;
        minus_u(i) = minus_u(i) - e;
        minus_state = nlssmodel(temp_x,minus_u);
        B(:,i) = (plus_state - minus_state)/(2*e);
    end


end

% Calculation of terminal cost, gradient and hessian

function [lf,lf_x,lf_xx] = final_cost(x)
   
    Q = diag([10000 10000 1]);
    xdes = [50;25;-0];
    lf = (x-xdes)'*Q*(x-xdes);
    lf_x = 2*Q*(x-xdes);
    lf_xx = 2*Q; 
end
    

function [cost,x_new] = forward_prop(x0,u)
    N = 100;
    dt = 0.01;
    x_new = zeros(3,N);
    x_new(:,1) = x0;
    cost_traj = 0; %starting cost
    for i = 1:N-1
        x_new(:,i+1) = nlssmodel(x_new(:,i),u(:,i));
        l = running_cost(x_new(:,i),u(:,i));
        cost_traj = cost_traj + dt*l;
    end
    
    %Adding the final cost:
    cost = cost_traj + final_cost(x_new(:,N));
    
end

%Computing gradient of communication costs using fin-diff
function [cc_x] = comm_grad(x,cw,cc,g_x,g_y,map_powers)
    p = 1e-2;
    cc_x = zeros(3,1);
    for k = 1:3
        x_plus = x;
        x_plus(k) = x_plus(k)+p;

        x_minus = x;
        x_minus(k) = x_minus(k) - p;

        [~, x_m] = min(abs(g_x(1, :) - x_minus(1)));
        [~, y_m] = min(abs(g_y(:, 1) - x_minus(2)));
        cc_m = map_powers(y_m,x_m) * cw;

        [~, x_p] = min(abs(g_x(1, :) - x_plus(1)));
        [~, y_p] = min(abs(g_y(:, 1) - x_plus(2)));
        
        cc_p = map_powers(y_p,x_p) * cw;
        cc_x(k) = (cc_p-cc_m)/(2*p);
    end    
end

% Computing the Hessian of communication cost using fin-diff 
function [cc_xx] = comm_hess(x,cw,cc,g_x,g_y,map_powers)
    p = 1e-2;
    cc_xx = zeros(3,3);
    for k = 1:3
        x_plus = x;
        x_plus(k) = x_plus(k)+p;

        x_minus = x;
        x_minus(k) = x_minus(k) - p;
        
        [~, x_p] = min(abs(g_x(1, :) - x_plus(1)));
        [~, y_p] = min(abs(g_y(:, 1) - x_plus(2)));
        cc_p = map_powers(y_p,x_p) * cw;

        [~, x_m] = min(abs(g_x(1, :) - x_minus(1)));
        [~, y_m] = min(abs(g_y(:, 1) - x_minus(2)));
        cc_m = map_powers(y_m,x_m) * cw;

        cc_xx(k,k) = (cc_p-2*cc+cc_m)/(p^2);
    end

end

%% Comm
%Extract channel sim
res = 40;
x_max = 50;
x_min = 0;
y_max = x_max;
y_min = x_min;
[g_x, g_y] = meshgrid(x_min:1/res:x_max,y_min:1/res:y_max);
load('broadcastmap.mat');
map_powers = map_total;

cw = 150; %communication cost weight 100k good

%% ILQR:
% Defining variables
its = 10000; %Maximum number of iterations
N = 100; % Length of evaluated control/state sequence
dt = 0.01; % Sample time

% Preallocating costs
fx = zeros(3,3,N);
fu = zeros(3,2,N);
l = zeros(1,N);
lx = zeros(3,N);
lxx = zeros(3,3,N);
lu = zeros(2,N);
luu = zeros(2,2,N);
alpha = 1;
quit = false; %End condition
x0 = [0;30;0.03]; %Initial condition
lambda = 0.5;
l_factor = 10;
first_traj = zeros(3,N);
cost_tracker = zeros(1,N);
thet = atan2(5,5);
vel = 0.05;
best_trajs = zeros(3,N);
best_u = zeros(2,N);
cc_tot = 0;


% Poor nominal trajectory created in MATLAB

% Load the MAT file
data = load('upload_line.mat');

points_interp = data.points_interp;
x = points_interp(:,1);
y = points_interp(:,2);

% Compute differences between points in a row
dx = diff(x); % delta_x
dy = diff(y); % delta_y

% Compute theta
theta = atan2(dy, dx);

theta = [theta; theta(end)]; % add extra to match array lengths
u_init = zeros(2,N);

% Calculating approximate controls from trajectory
for i=2:N
   dx_i = x(i) - x(i-1);
   dy_i = y(i) - y(i-1);
   vel = sqrt(dx_i^2 + dy_i^2) / (dt);
   ang_vel = (theta(i) - theta(i-1)) / (dt);
   u_init(:, i-1) = [vel; ang_vel]; 
end


u_curr = u_init; %Initial control
[~,x_first] = forward_prop(x0,u_init); %initial trajectory
threshold = 10; %Convergence threshold
check = true; %Checking convergence threshold

% Ellipse parameters
xe = 30;  % Center (x-coordinate)
ye = 30;  % Center (y-coordinate)
rx = 4;  % Semi-major axis (along x)
ry = 4;  % Semi-minor axis (along y)

% Generate ellipse points for obstacle
vin = linspace(0, 2*pi, 100); 
x_ellipse = xe + rx * cos(vin);
y_ellipse = ye + ry * sin(vin);


figure
plot(x_ellipse, y_ellipse, 'r', 'LineWidth', 2)
hold on

% Beginning of iLQR algorithm

for i = 1:its
    
    if quit == true
        disp('Convergence due to threshold')
        break
    end
    [cost_curr, x_curr] = forward_prop(x0,u_curr);
    if i == 1
        first_traj = x_curr;
    end
    prev_cost = cost_curr; %Cost update for new traj
    
    plot(x_curr(1,:),x_curr(2,:))
    
    
    %linearizing about new trajectory
    fprintf('Iteration %f\n',i);
    %fprintf('Curr Traj: %f\n', x_curr(1,:));
    cc_tot = 0;
    cc_x_tot = 0;
    cc_xx_tot = 0;
    %Linearizing and getting running costs for this trajectory
    for t = 1:N-1
        [A,B] = nlss_ders(x_curr(:,t),u_curr(:,t)); 
        fx(:,:,t) = eye(3) + A*dt;
        fu(:,:,t) = B*dt;
        [l1,lx1,lu1,lxx1,luu1] = running_cost(x_curr(:,t),u_curr(:,t));
        [bl1,blx1,blxx1] = barrier(x_curr(:,t));
        pforc = x_curr(:,t); 
        % Find index in map closest to current location

        [~, x_idx] = min(abs(g_x(1, :) -pforc(1)));  % X index closest to curr location
        [~, y_idx] = min(abs(g_y(:, 1) - pforc(2)));  % Y index closest to curr location
        
        % Evaluate communication cost at this location
        cc = map_powers(y_idx,x_idx)*cw;
        
        cc_x = comm_grad(x_curr(:,t),cw,cc,g_x,g_y,map_powers);
        cc_xx = comm_hess(x_curr(:,t),cw,cc,g_x,g_y,map_powers);
        cc_x_tot = cc_x_tot + cc_x;
        cc_xx_tot = cc_xx_tot + cc_xx;
        cc_tot = cc_tot + cc;
        l(t) = (l1+bl1+cc)*dt;
        lx(:,t) = (lx1+blx1+cc_x)*dt;
        lu(:,t) = lu1*dt;
        lxx(:,:,t) = (lxx1+blxx1+cc_xx)*dt;
        luu(:,:,t) = luu1*dt;
    end
    %Term for final state
    [lf,lxf,lxxf] = final_cost(x_curr(:,N));
    l(N) = lf + cc_tot;
    lx(:,N) = lxf + cc_x_tot;
    lxx(:,:,N) = lxxf+ cc_xx_tot;
    
    % Backpropagation:
    P = l(N);
    Px = lx(:,N);
    Pxx = lxx(:,:,N);
    
    K = zeros(2,3,N);
    k = zeros(2,N);
    
    for t = N-1:-1:1
        Qx = lx(:,t) + fx(:,:,t)'*Px;
        Qu = lu(:,t) + fu(:,:,t)'*Px;
        Qxx = lxx(:,:,t) + fx(:,:,t)'*Pxx*fx(:,:,t);
        Qux = fu(:,:,t)'*Pxx*fx(:,:,t);
        Quu = luu(:,:,t) + fu(:,:,t)'*Pxx*fu(:,:,t);
        
        %Quu might be NSD, so we force it to be PSD (see studywolf ref.)
        [V, D] = eig(Quu);   % Eigenvalue decomposition
        D(D < 0) = 0;        % Set negative eigenvalues to zero
        D = D + lambda * eye(size(D));  % Regularization term
        Quu_inv = V * diag(1 ./ diag(D)) * V'; %Quu inverse
        %Updating Gains for new input sequence
        K(:,:,t) = -Quu_inv*Qux;
        k(:,t) = -Quu_inv*Qu;
        
        %Updating cost-to-go info
        P = -0.5*k(:,t)'*Quu*k(:,t);
        Px = Qx - K(:,:,t)'*Quu*k(:,t);
        Pxx = Qxx - K(:,:,t)'*Quu*K(:,:,t);
    end

    %Testing new input sequence
    x_new = zeros(3,N);
    x_new(:,1) = x0;
    u_update = zeros(2,N);
    for j = 1:N-1
        
        u_update(:,j) = u_curr(:,j) + alpha*k(:,j) + K(:,:,j)*(x_new(:,j) ...
            -x_curr(:,j));
        %fprintf('u: %f\n',u_update(:,j))
        [x_new(:,j+1)] = nlssmodel(x_new(:,j),u_update(:,j));
        
    end
  
    [cost_update,x_updatetraj] = forward_prop(x0,u_update);
    
    %Levenberg-Marquardt heuristic

    if cost_update < prev_cost
        fprintf('Final Pos: %f, %f, %f,cost: %f\n',x_updatetraj(1,N),x_updatetraj(2,N),x_updatetraj(3,N),cost_update)
        best_trajs = x_updatetraj; 
        best_u = u_update;
        lambda = lambda / l_factor;
        u_curr = u_update;
        cost_curr = cost_update;
        cost_tracker(i) = cost_curr;
        if i > 1 && ((abs(cost_curr-prev_cost)) < threshold)
            fprintf('Final Traj: %f\n',x_updatetraj(:,N))
            quit = true;
        end
    else
        lambda=lambda*l_factor;
        if lambda > 1000
            disp('Convergence due to lambda')
            break
        end
        fprintf('Current lambda: %f\n',lambda)
    end

   
    
end

title('Evolution of attempted trajectories')
xlabel('x (m)')
ylabel('y (m)')
hold off

figure;
hold on;

% Plot of communication cost heatmap
imagesc([x_min x_max], [y_min y_max], map_powers); 
colormap(jet); 
colorbar; 
set(gca, 'YDir', 'normal'); 
xlabel('x (m)', 'FontWeight', 'bold');
ylabel('y (m)', 'FontWeight', 'bold');
title('Expected Transmission Power (dBm) with Trajectory', 'FontWeight', 'bold');
axis([x_min x_max y_min y_max]); 

%Plotting optimal and initial trajectories
plot(best_trajs(1,:), best_trajs(2,:), 'k-', 'LineWidth', 2); % White trajectory
plot(x, y, 'k--', 'LineWidth', 2); % Dashed black initial trajectory

% Plotting obstacle
plot(x_ellipse, y_ellipse, 'r', 'LineWidth', 2);

legend({'Optimal Traj', 'Initial Traj', 'Obstacle'});

hold off; % Stop adding to the plot

cost_evl = nonzeros(cost_tracker);

figure;
plot(1:numel(cost_evl),cost_evl);
title('Cost vs Update Iterations')
xlabel('Iterations')
ylabel('Cost')

R = diag([8 3]); 

% Compute total control cost
control_cost = 0;
for t = 1:N-1
    control_cost = control_cost + best_u(:,t)' * R * best_u(:,t) * dt;
end
