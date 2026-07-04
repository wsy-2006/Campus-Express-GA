%% 校园快递驿站选址
clear; clc; close all;
tic;

% 1: 基础结果     2: 精英对比
% 3: 自适应对比   4: 参数分析
exp = 1;

%% 数据
points = [5,12,120; 10,25,180; 15,8,100; 18,20,150; 22,5,80;
          25,18,160; 30,10,140; 32,28,110; 38,15,170; 42,25,190];
x_i = points(:,1); y_i = points(:,2); w_i = points(:,3);
x_min = 0; x_max = 50; y_min = 0; y_max = 30;
obj = @(x,y) sum(w_i .* sqrt((x - x_i).^2 + (y - y_i).^2));

%% 参数
N = 100; E = 10; k = 2; eta = 2; step = [5, 3];
stop_gen = 50; tol = 0.001; max_gen = 500; runs = 20;

%% 跑实验
switch exp
    case 1
        fprintf('基础算法\n');
        use_elite = 1;
        adaptive = 0;
        pm = 0.1;
        run_exp();
    case 2
        fprintf('精英对比\n');
        fprintf('\n--- 无精英 ---\n');
        use_elite = 0;
        adaptive = 0;
        pm = 0.1;
        run_exp();
        fprintf('\n--- 有精英 ---\n');
        use_elite = 1;
        adaptive = 0;
        pm = 0.1;
        run_exp();
    case 3
        fprintf('变异对比\n');
        fprintf('\n--- 固定pm=0.1 ---\n');
        use_elite = 1;
        adaptive = 0;
        pm = 0.1;
        run_exp();
        fprintf('\n--- 自适应 ---\n');
        use_elite = 1;
        adaptive = 1;
        run_adaptive();
    case 4
        fprintf('参数分析\n');
        for pm = [0.05, 0.1, 0.2]
            fprintf('\n--- pm=%.2f ---\n', pm);
            use_elite = 1;
            adaptive = 0;
            run_exp();
        end
end
toc;

%% 固定变异
function run_exp()
    % 拿外面的变量
    N = evalin('caller', 'N'); E = evalin('caller', 'E');
    k = evalin('caller', 'k'); eta = evalin('caller', 'eta');
    step = evalin('caller', 'step'); max_gen = evalin('caller', 'max_gen');
    runs = evalin('caller', 'runs'); stop_gen = evalin('caller', 'stop_gen');
    tol = evalin('caller', 'tol'); x_min = evalin('caller', 'x_min');
    x_max = evalin('caller', 'x_max'); y_min = evalin('caller', 'y_min');
    y_max = evalin('caller', 'y_max'); obj = evalin('caller', 'obj');
    use_elite = evalin('caller', 'use_elite');
    adaptive = evalin('caller', 'adaptive');
    pm = evalin('caller', 'pm');
    
    results = zeros(runs, 3);
    gens = zeros(runs, 1);
    
    for r = 1:runs
        fprintf('  %d/%d\n', r, runs);
        rng('shuffle');
        
        pop = [x_min + (x_max - x_min) * rand(N, 2)];
        fit = zeros(N,1);
        for i = 1:N
            fit(i) = -obj(pop(i,1), pop(i,2));
        end
        
        best_history = zeros(max_gen,1);
        stop_cnt = 0;
        prev = -inf;
        
        for gen = 1:max_gen
            if use_elite
                [~, idx] = sort(fit, 'descend');
                elites = pop(idx(1:E), :);
                n_off = N - E;
                parents = zeros(n_off, 2);
                for i = 1:n_off
                    cand = randi(N, k, 1);
                    [~, b] = max(fit(cand));
                    parents(i,:) = pop(cand(b), :);
                end
            else
                n_off = N;
                parents = zeros(n_off, 2);
                for i = 1:n_off
                    cand = randi(N, k, 1);
                    [~, b] = max(fit(cand));
                    parents(i,:) = pop(cand(b), :);
                end
            end
            
            % 交叉
            off = zeros(n_off, 2);
            idx = randperm(n_off);
            parents = parents(idx, :);
            for i = 1:2:n_off-1
                p1 = parents(i,:); p2 = parents(i+1,:);
                for d = 1:2
                    u = rand();
                    if u <= 0.5
                        beta = (2*u)^(1/(eta+1));
                    else
                        beta = (1/(2*(1-u)))^(1/(eta+1));
                    end
                    c1 = 0.5*((1+beta)*p1(d) + (1-beta)*p2(d));
                    c2 = 0.5*((1-beta)*p1(d) + (1+beta)*p2(d));
                    off(i, d) = max(x_min, min(x_max, c1));
                    off(i+1, d) = max(y_min, min(y_max, c2));
                end
            end
            
            % 变异
            for i = 1:n_off
                if rand() < pm
                    off(i,1) = max(x_min, min(x_max, off(i,1) + step(1)*randn()));
                    off(i,2) = max(y_min, min(y_max, off(i,2) + step(2)*randn()));
                end
            end
            
            off_fit = zeros(n_off,1);
            for i = 1:n_off
                off_fit(i) = -obj(off(i,1), off(i,2));
            end
            
            if use_elite
                new_pop = [elites; off];
                new_fit = [fit(idx(1:E)); off_fit];
                [~, idx2] = sort(new_fit, 'descend');
                pop = new_pop(idx2(1:N), :);
                fit = new_fit(idx2(1:N));
            else
                pop = off;
                fit = off_fit;
            end
            
            best_history(gen) = -fit(1);
            
            if gen > 1
                if abs(fit(1) - prev) / abs(prev) < tol
                    stop_cnt = stop_cnt + 1;
                    if stop_cnt >= stop_gen
                        break;
                    end
                else
                    stop_cnt = 0;
                end
            end
            prev = fit(1);
        end
        results(r,:) = [pop(1,1), pop(1,2), -fit(1)];
        gens(r) = length(best_history(best_history>0));
    end
    
    fprintf('  最优: %.4f\n', min(results(:,3)));
    fprintf('  平均: %.4f\n', mean(results(:,3)));
    fprintf('  标准差: %.6f\n', std(results(:,3)));
    fprintf('  代数: %.1f\n', mean(gens));
end

%% 自适应变异
function run_adaptive()
    N = evalin('caller', 'N'); E = evalin('caller', 'E');
    k = evalin('caller', 'k'); eta = evalin('caller', 'eta');
    step = evalin('caller', 'step'); max_gen = evalin('caller', 'max_gen');
    runs = evalin('caller', 'runs'); stop_gen = evalin('caller', 'stop_gen');
    tol = evalin('caller', 'tol'); x_min = evalin('caller', 'x_min');
    x_max = evalin('caller', 'x_max'); y_min = evalin('caller', 'y_min');
    y_max = evalin('caller', 'y_max'); obj = evalin('caller', 'obj');
    
    pm_base = 0.1; pm_min = 0.05; pm_max = 0.3;
    results = zeros(runs, 3);
    gens = zeros(runs, 1);
    
    for r = 1:runs
        fprintf('  %d/%d\n', r, runs);
        rng('shuffle');
        
        pop = [x_min + (x_max - x_min) * rand(N, 2)];
        fit = zeros(N,1);
        for i = 1:N
            fit(i) = -obj(pop(i,1), pop(i,2));
        end
        
        best_history = zeros(max_gen,1);
        stop_cnt = 0;
        prev = -inf;
        
        for gen = 1:max_gen
            div = std(pop(:,1)) + std(pop(:,2));
            max_div = (x_max - x_min)/2 + (y_max - y_min)/2;
            pm = pm_base * (1 + (1 - div/max_div));
            pm = max(pm_min, min(pm_max, pm));
            
            [~, idx] = sort(fit, 'descend');
            elites = pop(idx(1:E), :);
            n_off = N - E;
            parents = zeros(n_off, 2);
            for i = 1:n_off
                cand = randi(N, k, 1);
                [~, b] = max(fit(cand));
                parents(i,:) = pop(cand(b), :);
            end
            
            off = zeros(n_off, 2);
            idx2 = randperm(n_off);
            parents = parents(idx2, :);
            for i = 1:2:n_off-1
                p1 = parents(i,:); p2 = parents(i+1,:);
                for d = 1:2
                    u = rand();
                    if u <= 0.5
                        beta = (2*u)^(1/(eta+1));
                    else
                        beta = (1/(2*(1-u)))^(1/(eta+1));
                    end
                    c1 = 0.5*((1+beta)*p1(d) + (1-beta)*p2(d));
                    c2 = 0.5*((1-beta)*p1(d) + (1+beta)*p2(d));
                    off(i, d) = max(x_min, min(x_max, c1));
                    off(i+1, d) = max(y_min, min(y_max, c2));
                end
            end
            
            for i = 1:n_off
                if rand() < pm
                    off(i,1) = max(x_min, min(x_max, off(i,1) + step(1)*randn()));
                    off(i,2) = max(y_min, min(y_max, off(i,2) + step(2)*randn()));
                end
            end
            
            off_fit = zeros(n_off,1);
            for i = 1:n_off
                off_fit(i) = -obj(off(i,1), off(i,2));
            end
            
            new_pop = [elites; off];
            new_fit = [fit(idx(1:E)); off_fit];
            [~, idx3] = sort(new_fit, 'descend');
            pop = new_pop(idx3(1:N), :);
            fit = new_fit(idx3(1:N));
            
            best_history(gen) = -fit(1);
            
            if gen > 1
                if abs(fit(1) - prev) / abs(prev) < tol
                    stop_cnt = stop_cnt + 1;
                    if stop_cnt >= stop_gen
                        break;
                    end
                else
                    stop_cnt = 0;
                end
            end
            prev = fit(1);
        end
        results(r,:) = [pop(1,1), pop(1,2), -fit(1)];
        gens(r) = length(best_history(best_history>0));
    end
    
    fprintf('  最优: %.4f\n', min(results(:,3)));
    fprintf('  平均: %.4f\n', mean(results(:,3)));
    fprintf('  标准差: %.6f\n', std(results(:,3)));
    fprintf('  代数: %.1f\n', mean(gens));
end