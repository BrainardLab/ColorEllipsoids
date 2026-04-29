% -------------------------------------------------------------------------
% Goal
%   Build a plane that includes the achromatic axis and the S cone isolating
%   direction, and that maps this to a two-dimensional model space plane.
%
% High-level steps
%   1) Sample points on the desired plane
%   2) Map those points cc → LMS → RGB.
%   3) In RGB, intersect the plane with the display cube [0,1]^3 (polygon).
%   4) From the polygon’s 4 “corners,” compute the 2D↔RGB linear transform.
% -------------------------------------------------------------------------

% Clear and close
clear all; close all;

% Load calibration
oxfordMaterialDir = fullfile(getpref('ColorEllipsoids','ELPSMaterials'),'OxfordCalibrationAndXforms');
calPath = oxfordMaterialDir;
oxfordCalNameBase = 'wishart_displaypp_rgb_spectra';
calDate = '2026-04-28';
oxfordCalFile = fullfile(oxfordMaterialDir,sprintf('%s-%s.mat',oxfordCalNameBase,calDate));
calData = load(oxfordCalFile);
S = WlsToS(calData.wls);
B_monitor = calData.rgb_spd;

% Get LMS data and build xform matrics
coneData = load('T_cones_ss10');
T_cones = SplineCmf(coneData.S_cones_ss10,coneData.T_cones_ss10,S);
M_RGBToLMS = T_cones*B_monitor;
M_LMSToRGB = inv(M_RGBToLMS);
ambientLMS = zeros(3,1);

% In case we want to save some figures
% output_fig_dir = fullfile(oxfordMaterialDir, 'Plots', calDate);
% if ~isfolder(output_fig_dir)           
%     [ok, msg] = mkdir(output_fig_dir);
%     if ~ok; error('Could not create folder "%s": %s', output_fig_dir, msg); end
% end

% Background/ambient and transforms (all 3x1 or 3x3 as noted)
bgRGB = [0.5 0.5 0.5]';
bgLMS = M_RGBToLMS*bgRGB;

% % Define the isolating plane metadata 
isolating_plane = 'AchromS';           % label for plots/titles
isolating_dims  = [1,2];               % use X=R (1) and Z=B (3) when finding corners

% P_cc is 3×3 cone-contrast rows: [L M S].
% We pick exactly three points that lie on the desired plane:
%   • an origin, a L-only point, and S-only point.
% Any two independent vectors from these three will span the entire LS (2D) plane.
%
% For some reason, Fangfang decided to violate PTB conventions and put the
% key vectors in the rows, rather than columns, of this matrix.  That is
% why there are lots of transpose operators in the conversion steps below.
% I am leaving this the way it is, but sighing as I do.
P_cc = [0,    0,      0;          % origin (bg)
        0.15, 0.15,   0.15;       % +L, +M, +S (achrom) 
        0,    0,      0.15];      % L = 0, M = 0, +S

% --- Map cc → LMS → RGB (subtract ambient for device modeling)
LMS_3d = ContrastToExcitation(P_cc', bgLMS) - ambientLMS;    % (3×N)
Pts_RGB_all = (M_LMSToRGB * LMS_3d)';                       % (N×3), each row ∈ RGB

% --- Sanity check: back-transform RGB→LMS→cc and verify M-cone is ~0
%
% Note that LMS_3d_sanity and conContrast_3d_sanity are in PTB convention,
% with key vectors in columns.
LMS_3d_sanity          = M_RGBToLMS * Pts_RGB_all' + ambientLMS;
coneContrast_3d_sanity = ExcitationToContrast(LMS_3d_sanity, bgLMS);
if max(max(abs(coneContrast_3d_sanity'-P_cc))) > 1e-4
    error('Sanity check failed, contrast calc does not invert properly.');
end

%% Select an in-gamut subset and derive the plane→RGB transform from corners
%
% Keep only points well inside [0,1]^3 (strict bounds to avoid edge noise)
% This was in the LS code that this routine is derived from, but here has
% no effect since all the points are in gamut.
% 
% Pts_RGB, Pts_coneContrast and Pts_LMS are back to the convention with key values
% in rows.
mask_bds = [0, 1];
mask = all(Pts_RGB_all > mask_bds(1) & Pts_RGB_all < mask_bds(2), 2);
idx = find(mask);
Pts_RGB          = Pts_RGB_all(idx, :);
Pts_coneContrast = coneContrast_3d_sanity(:,idx)';  % (Nsel×3), for reference/saving
Pts_LMS          = LMS_3d_sanity(:,idx)';

% Define two in-plane spanning vectors in RGB and the plane origin:
%   • origin: the mean of the selected points (robust to which 2 survive)
%   • v1: from origin to the first selected point
%   • v2: from origin to the last selected point
% These two vectors (unless collinear) span the plane in RGB space.
% planeCubeBoundarySample then shoots rays in this plane and finds the
% intersection polygon with the display cube.
Pts_RGB_mean = mean(Pts_RGB, 1);
[inGamt_Pts_RGB, corner_Pts_RGB, e1, e2] = planeCubeBoundarySample( ...
    Pts_RGB(2,:) - Pts_RGB_mean, ...   % v1 in RGB plane
    Pts_RGB(3,:) - Pts_RGB_mean, ...   % v2 in RGB plane (distinct from v1)
    Pts_RGB_mean, ...                  % plane origin in RGB
    'intersectionDims', isolating_dims);

% It ought to be the case that each of corner_Pts_RGB rows is in the
% desired plane. Convert RGB -> LMS -> cc and regress to check.
checkLMS = M_RGBToLMS*corner_Pts_RGB' + ambientLMS;
checkCC = ExcitationsToContrast(checkLMS,bgLMS) ;
checkRegress = P_cc(2:3,:)';
checkCCRegress = checkRegress*(checkRegress\checkCC);
if (max(max(abs(checkCC-checkCCRegress))) > 1e-4)
    error('Identified corner points not in desired cone contrast plane');
end

% Solve for 2D→RGB transform using 4 labeled plane points (±1,±1)
% We treat plane coordinates as [w1, w2, 1] with w ∈ {−1, +1}.
% The corners in 2D (Pts_W) map to the 3D RGB corners found above.
corner_Pts_2DW = [-1, -1, 1;
                  -1,  1, 1;
                   1,  1, 1;
                   1, -1, 1];                % (4×3), homogeneous 2D points

% Pts_RGB_corners' = M_2DWToRGB * Pts_W'
M_2DWToRGB = corner_Pts_RGB' * pinv(corner_Pts_2DW');
M_RGBTo2DW = inv(M_2DWToRGB);

% Verify the 4 corner constraints are satisfied (loose tolerance for sampling)
if max(abs(M_2DWToRGB * corner_Pts_2DW' - corner_Pts_RGB')) > 1e-4
    error('Corner fit check failed: 2D→RGB transform is inconsistent.');
end

% Build a visualization grid in the 2D plane and map to RGB for plotting
ngrid_1d_w     = 5;
ngrid_1d_w_bds = [-0.7, 0.7];
[s2, t2] = ndgrid(linspace(ngrid_1d_w_bds(1), ngrid_1d_w_bds(2), ngrid_1d_w), ...
                  linspace(ngrid_1d_w_bds(1), ngrid_1d_w_bds(2), ngrid_1d_w));
grid_Pts_2DW = [s2(:), t2(:)];                          % (K×2)
grid_Pts_3DW = [grid_Pts_2DW, ones(ngrid_1d_w^2, 1)];   % (K×3) 
grid_Pts_RGB = (M_2DWToRGB * grid_Pts_3DW')';           % (K×3)
grid_Pts_LMS = M_RGBToLMS * grid_Pts_RGB' + ambientLMS;
grid_Pts_cc = ExcitationToContrast(grid_Pts_LMS, bgLMS);

inGamt_Pts_LMS = M_RGBToLMS*inGamt_Pts_RGB' + ambientLMS;
inGamt_Pts_cc = ExcitationsToContrast(inGamt_Pts_LMS,bgLMS)';

% Check that all the grid points in cc are spanned by the desired
% basis functions.
checkGridRegress = checkRegress*(checkRegress\grid_Pts_cc);
if (max(max(abs(grid_Pts_cc-checkGridRegress))) > 1e-4)
    error('Identified grid points not in desired cone contrast plane');
end

% Also compute the corresponding corner points.  We also did this
% above in a check.
corner_Pts_LMS = M_RGBToLMS * corner_Pts_RGB' + ambientLMS;
corner_Pts_cc = ExcitationToContrast(corner_Pts_LMS, bgLMS);

% figure B: model space in cone contrast space
figure; ax = gca; hold(ax,'on');

% AchromS plane (semi-transparent polygon)
corner_Pts_cctrans = corner_Pts_cc';
grid_Pts_cctrans = grid_Pts_cc';
h1 = fill3(corner_Pts_cctrans(:,1), corner_Pts_cctrans(:,2), corner_Pts_cctrans(:,3), ...
           [0.9 0.9 0.9], 'FaceAlpha',0.35, 'EdgeColor','k', 'LineWidth',1.5);

% Colored samples on the plane (per-point RGB color)
scatter3(grid_Pts_cctrans(:,1), grid_Pts_cctrans(:,2), grid_Pts_cctrans(:,3), ...
         100, grid_Pts_RGB, 'filled', 'MarkerEdgeColor','none');

% Boundary trace and plane corners
plot3(inGamt_Pts_cc(:,1), inGamt_Pts_cc(:,2), inGamt_Pts_cc(:,3), 'k-');
scatter3(corner_Pts_cctrans(:,1), corner_Pts_cctrans(:,2), corner_Pts_cctrans(:,3), ...
         100, 'k', 'filled');

% Axes styling
xlabel('L'); ylabel('M'); zlabel('S');
axis(ax,'equal'); axis(ax,'tight'); box(ax,'on'); grid(ax,'on');
set(ax, 'XLim',[-1 1], 'YLim',[-1 1], 'ZLim',[-1 1], ...
        'XTick',-1:0.25:1, 'YTick',-1:0.25:1, 'ZTick',-1:0.25:1, ...
        'FontSize',12);

legend(h1, {sprintf('%s plane', isolating_plane), ...
                 });
title('LMS contrast space');
view(ax,3);

% figure C: linear RGB
figure; ax = gca; hold(ax,'on');

% AchromS plane (semi-transparent polygon)
h1 = fill3(corner_Pts_RGB(:,1), corner_Pts_RGB(:,2), corner_Pts_RGB(:,3), ...
           [0.9 0.9 0.9], 'FaceAlpha',0.35, 'EdgeColor','k', 'LineWidth',1.5);

% Colored samples on the plane (per-point RGB color)
scatter3(grid_Pts_RGB(:,1), grid_Pts_RGB(:,2), grid_Pts_RGB(:,3), ...
         100, grid_Pts_RGB, 'filled', 'MarkerEdgeColor','none');

% Boundary trace and plane corners
plot3(inGamt_Pts_RGB(:,1), inGamt_Pts_RGB(:,2), inGamt_Pts_RGB(:,3), 'k-');
scatter3(corner_Pts_RGB(:,1), corner_Pts_RGB(:,2), corner_Pts_RGB(:,3), ...
         100, 'k', 'filled');

% Two basis arrows from the same origin (combine in one quiver3 call)
o = Pts_RGB(1,:);                     % origin
E = [e1(:) e2(:)];                    % 3x2 basis (columns = e1,e2)
quiver3(o(1)*[1 1], o(2)*[1 1], o(3)*[1 1], ...
        E(1,:),   E(2,:),   E(3,:), 0, ...
        'LineWidth',2, 'MaxHeadSize',0.5, 'Color','k');

% Axes styling
xlabel('R'); ylabel('G'); zlabel('B');
axis(ax,'equal'); axis(ax,'tight'); box(ax,'on'); grid(ax,'on');
set(ax, 'XLim',[0 1], 'YLim',[0 1], 'ZLim',[0 1], ...
        'XTick',0:0.25:1, 'YTick',0:0.25:1, 'ZTick',0:0.25:1, ...
        'FontSize',12);

legend(h1, {sprintf('%s plane', isolating_plane), ...
                 });
title('RGB space');
view(ax,3);
%outfile = fullfile(output_fig_dir, 'LSisolating_RGB.pdf');  % target PDF
%exportgraphics(gcf, outfile, 'ContentType','vector');      

% figure D: model space (2D)
% Precompute colors for each panel (still plotting in the inner loop)
C_plane  = grid_Pts_RGB;                               % panel 1 colors (LS plane)
C_all = {C_plane};
T_all = {sprintf('%s plane', isolating_plane)};

X = grid_Pts_2DW(:,1);
Y = grid_Pts_2DW(:,2);
K = ngrid_1d_w^2;

figure;
for m = 1
    subplot(1,2,m); hold on

    % point-by-point scatter with panel-specific colors
    for n = 1:K
        c = C_all{m}(n,:);  % 1x3 RGB
        scatter(X(n), Y(n), 125, 'filled', 'MarkerFaceColor', c, 'MarkerEdgeColor','none');
    end

    % corners + polygon
    scatter(corner_Pts_2DW(:,1), corner_Pts_2DW(:,2), 100, 'filled', 'MarkerFaceColor','k');
    plot([corner_Pts_2DW(:,1); corner_Pts_2DW(1,1)], ...
         [corner_Pts_2DW(:,2); corner_Pts_2DW(1,2)], 'k-');

    % axes, ticks, labels
    xlim([-1.1, 1.1]); ylim([-1.1, 1.1]);
    xticks(linspace(-0.7, 0.7, 5)); yticks(linspace(-0.7, 0.7, 5));
    axis square; box on; grid on;
    xlabel('Model space dimension 1'); ylabel('Model space dimension 2');
    title(T_all{m});
    set(gca,'FontSize',12)
end

set(gcf, 'Units','normalized', 'Position',[0 0 0.5 0.4]);
set(gcf, 'PaperUnits','inches', 'PaperSize',[20 11]);   % for export
%outfile = fullfile(output_fig_dir, 'LSisolating_2DW.pdf');  % target PDF
%exportgraphics(gcf, outfile, 'ContentType','vector');     

% Save key output
flag_save_data = true;
if flag_save_data
    save(fullfile(calPath,sprintf('ModelSpace_%s',calDate)), 'Pts_RGB', 'Pts_coneContrast', 'Pts_LMS', 'M_2DWToRGB', 'M_RGBTo2DW', 'M_RGBToLMS', 'M_LMSToRGB', ...
       'bgRGB', 'bgLMS', 'ambientLMS');
    
    file_output_path_M = {fullfile(calPath, 'M_2DWToRGB'), ...
                          fullfile(calPath, 'M_RGBTo2DW'),...
                          fullfile(calPath, 'M_LMSToRGB'),...
                          fullfile(calPath, 'M_RGBToLMS')};

    % Ensure the output folder exists
    for i = 1:length(file_output_path_M)
        if ~exist(file_output_path_M{i}, 'dir')
            mkdir(file_output_path_M{i});
        end
    end

    % Specify the filenames
    filename1 = sprintf('M_2DWToRGB_DISPPP_%s.csv', calDate);
    outputName1 = fullfile(file_output_path_M{1},filename1);
    filename2 = sprintf('M_RGBTo2DW_DISPPP_%s.csv', calDate);
    outputName2 = fullfile(file_output_path_M{2},filename2);
    filename3 = sprintf('M_LMSToRGB_DISPPP_%s.csv', calDate);
    outputName3 = fullfile(file_output_path_M{3},filename3);
    filename4 = sprintf('M_RGBToLMS_DISPPP_%s.csv', calDate);
    outputName4 = fullfile(file_output_path_M{4},filename4);

    % Save the matrices to CSV files
    writematrix(round(M_2DWToRGB,8), outputName1);
    writematrix(round(M_RGBTo2DW,8), outputName2);
    writematrix(round(M_LMSToRGB,8), outputName3);
    writematrix(round(M_RGBToLMS,8), outputName4);
end


