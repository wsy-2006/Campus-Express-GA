% 校园快递驿站选址 - 需求点分布图
clear; clc; close all;

% 需求点数据：编号, X, Y, 需求量
data = [
    1,  5,  12, 120;
    2,  10, 25, 180;
    3,  15, 8,  100;
    4,  18, 20, 150;
    5,  22, 5,  80;
    6,  25, 18, 160;
    7,  30, 10, 140;
    8,  32, 28, 110;
    9,  38, 15, 170;
    10, 42, 25, 190;
];

x = data(:, 2);
y = data(:, 3);
w = data(:, 4);
idx = data(:, 1);

% 创建图形
figure('Position', [100, 100, 800, 600]);

% 绘制气泡图
scatter(x, y, w*1.5, 'filled', 'MarkerFaceColor', [0.85 0.33 0.10], ...
    'MarkerEdgeColor', 'k', 'LineWidth', 1.2);
hold on;

% 在每个点旁标注编号
for i = 1:length(idx)
    text(x(i)+0.8, y(i)+0.8, sprintf('%d', idx(i)), 'FontSize', 11, ...
        'FontWeight', 'bold', 'Color', [0.2 0.2 0.2]);
end

% 标注搜索范围边界
xlim([-2, 52]);
ylim([-2, 32]);
rectangle('Position', [0, 0, 50, 30], 'EdgeColor', 'b', 'LineWidth', 1.5, ...
    'LineStyle', '--');

% 添加图例
h1 = scatter(nan, nan, 120, 'filled', 'MarkerFaceColor', [0.85 0.33 0.10], ...
    'MarkerEdgeColor', 'k', 'LineWidth', 1);
h2 = plot(nan, nan, 'b--', 'LineWidth', 1.5);


% 坐标轴与标题
xlabel('X 坐标', 'FontSize', 13);
ylabel('Y 坐标', 'FontSize', 13);
title('校园服务区域需求点分布图', 'FontSize', 15, 'FontWeight', 'bold');
grid on;
axis equal;

% 在图上添加需求量标注（可选：显示每个点的需求量数值）
for i = 1:length(idx)
    text(x(i)-1.5, y(i)-1.8, sprintf('w=%d', w(i)), 'FontSize', 9, ...
        'Color', [0.4 0.4 0.4]);
end

% 保存图片
saveas(gcf, '需求点分布图.png');