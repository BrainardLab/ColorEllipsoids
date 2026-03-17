function [contour_outer_unscaled, contour_inner_unscaled, contour_outer, ...
          contour_inner] = compute_contour_CI(M_contour, ref_xy, scaler)
%COMPUTE_CONTOUR_CI Extract inner and outer envelopes across a set of contours.
%
% This function takes a stack of contours sampled at matched angular
% locations and, for each angle, finds:
%   1) the innermost point (smallest distance to the reference), and
%   2) the outermost point (largest distance to the reference).
%
% It returns both the original envelopes and versions radially scaled away
% from the reference point.
%
% Inputs
% ------
% M_contour : nTheta x nDims x nContours array
%     Stack of contours. For each angular sample n, M_contour(n,:,k) gives
%     the coordinate of contour k at that angle.
%
% ref_xy : 1 x nDims vector
%     Reference point relative to which distances are computed.
%
% scaler : scalar, optional
%     Radial scaling factor applied to the inner and outer contours with
%     respect to ref_xy. Default is 5.
%
% Outputs
% -------
% contour_outer_unscaled : nTheta x nDims
%     Outermost contour before scaling.
%
% contour_inner_unscaled : nTheta x nDims
%     Innermost contour before scaling.
%
% contour_outer : nTheta x nDims
%     Outermost contour after radial scaling about ref_xy.
%
% contour_inner : nTheta x nDims
%     Innermost contour after radial scaling about ref_xy.
%
% Notes
% -----
% This function assumes that contours are already aligned across angle,
% i.e., index n corresponds to the same angular direction for all contours.

    if nargin < 3
        scaler = 5;
    end

    % M_contour is expected to be:
    %   nTheta    = number of angular samples per contour
    %   nDims     = spatial dimensionality (typically 2)
    %   nContours = number of contours in the stack
    nTheta    = size(M_contour, 1);
    nDims     = size(M_contour, 2);
    nContours = size(M_contour, 3);

    % L2norm(n,k) stores the Euclidean distance between the reference point
    % and the kth contour point at angular sample n.
    L2norm = NaN(nTheta, nContours);

    % idx_lb(n): index of the contour closest to ref_xy at angle n
    % idx_ub(n): index of the contour farthest from ref_xy at angle n
    [idx_lb, idx_ub] = deal(NaN(1, nTheta));

    for n = 1:nTheta
        % Extract all contour points at angular sample n and compute their
        % distances to the reference point.
        M_n = squeeze(M_contour(n, :, :)) - ref_xy';
        L2norm(n, :) = sqrt(M_n(1,:).^2 + M_n(2,:).^2);

        % Identify the inner and outer envelopes at this angle.
        [~, idx_lb(n)] = min(L2norm(n, :));
        [~, idx_ub(n)] = max(L2norm(n, :));
    end

    % Preallocate output arrays.
    [contour_outer_unscaled, contour_inner_unscaled, contour_outer, ...
        contour_inner] = deal(NaN(nTheta, nDims));

    for n = 1:nTheta
        % Extract the original outermost and innermost points.
        contour_outer_unscaled(n, :) = M_contour(n, :, idx_ub(n));
        contour_inner_unscaled(n, :) = M_contour(n, :, idx_lb(n));

        % Radially scale the displacement from ref_xy, then shift back.
        contour_outer(n, :) = ...
            (M_contour(n, :, idx_ub(n)) - ref_xy) .* scaler + ref_xy;
        contour_inner(n, :) = ...
            (M_contour(n, :, idx_lb(n)) - ref_xy) .* scaler + ref_xy;
    end
end