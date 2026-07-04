%% 种群规模敏感性分析（基础遗传算法，无精英策略）
clear; clc;
runs = 20;

%% 问题数据
points = [5,12,120; 10,25,180; 15,8,100; 18,20,150; 22,5,80;
          25,18,160; 30,10,140; 32,28,110; 38,15,170; 42,25,190];
x_i = points(:,1); y_i = points(:,2); w_i = points(:,3);
x_min = 0; x_max = 50; y_min = 0; y_max = 30;
obj = @(x,y) sum(w_i .* sqrt((x - x_i).^2 + (y - y_i).^2));

%% 固定参数（基础GA，无精英）
N_vals = [50, 100, 200];
k = 2; eta = 2; pm = 0.1; step = [5, 3];
stop_gen = 50; tol = 0.001; max_gen = 500;

fprintf('种群规模\t最优\t\t平均\t\t标准差\t\t平均代数\n');

for n_idx = 1:length(N_vals)
    N = N_vals(n_idx);
    results = zeros(runs, 3);
    gens = zeros(runs, 1);
    
    for r = 1:runs
        rng('shuffle');
        pop = [x_min + (x_max - x_min) * rand(N, 2)];
        fit = zeros(N,1);
        for i = 1:N
            fit(i) = -obj(pop(i,1), pop(i,2));
        end
        
        stop_cnt = 0; prev = -inf;
        best_history = zeros(max_gen,1);
        
        for gen = 1:max_gen
            % 锦标赛选择
            n_off = N;
            parents = zeros(n_off, 2);
            for i = 1:n_off
                cand = randi(N, k, 1);
                [~, b] = max(fit(cand));
                parents(i,:) = pop(cand(b), :);
            end
            
            % SBX交叉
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
            
            % 高斯变异
            for i = 1:n_off
                if rand() < pm
                    off(i,1) = max(x_min, min(x_max, off(i,1) + step(1)*randn()));
                    off(i,2) = max(y_min, min(y_max, off(i,2) + step(2)*randn()));
                end
            end
            
            % 评估子代
            off_fit = zeros(n_off,1);
            for i = 1:n_off
                off_fit(i) = -obj(off(i,1), off(i,2));
            end
            
            % 子代取代父代（无精英）
            pop = off;
            fit = off_fit;
            
            best_history(gen) = -fit(1);
            
            % 停滞判断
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
    
    fprintf('N=%-4d\t%.4f\t%.4f\t%.6f\t%.1f\n', ...
        N, min(results(:,3)), mean(results(:,3)), std(results(:,3)), mean(gens));
end