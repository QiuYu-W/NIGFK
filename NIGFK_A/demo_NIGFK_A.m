clear
clc
% 关闭所有警告信息
warning('off')
% 将当前目录下的所有子目录添加到搜索路径中
addpath(genpath(pwd));
tic;

params.lambda1  = 0.01; 
params.lambda2 = 1; 
params.beta   = 0.1; 
params.gamma  = 0.001; 

Train= load('yeast_2_view.mat');
[Anchors, ModelInfo] = Anchor_MVML(Train);

K_F = MI_FF(Train,Anchors);
K_FY = MI_FY(Train,Anchors);
K_T = MI_YY(Train,Anchors);

[allPSD, psdInfo] = CHECK_JOINT_PSD(K_F, K_FY, K_T);
rho = max(0, -min([psdInfo.minEigenvalue]));
K_X  = K_F;
K_XY = K_FY;
K_Y  = K_T;

if rho > 0  % 是PSD矩阵则跳过PSD
    z = 1 + rho;
    % Shared label kernel
    K_Y = (K_T + rho * eye(size(K_T,1))) / z;
    for v = 1:numel(K_F)
        dv = size(K_F{v},1);
        % Feature kernel
        K_X{v} = (K_F{v} + rho * eye(dv)) / z;
        % Cross-space kernel
        K_XY{v} = K_FY{v} / z;
    end
end

[feature_slc] = NIGFK(K_X, K_XY, K_Y, params);
