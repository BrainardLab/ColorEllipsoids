function [pg_union, pg_intersection, pg] = contour_union_intersection(A)
% A: nTheta x 2 x nContours

    nContours = size(A, 3);
    pg = cell(1, nContours);
    tol = 1e-10;

    for k = 1:nContours
        xy = A(:,:,k);

        % remove NaN rows
        xy = xy(all(isfinite(xy), 2), :);

        % remove repeated end point if identical to first
        if size(xy,1) > 1 && norm(xy(1,:) - xy(end,:)) < tol
            xy(end,:) = [];
        end

        % remove consecutive duplicate / near-duplicate points
        if size(xy,1) > 1
            dxy = diff(xy, 1, 1);
            keep = [true; vecnorm(dxy, 2, 2) > tol];
            xy = xy(keep, :);
        end

        % reorder by polar angle around centroid
        ctr = mean(xy, 1);
        theta = atan2(xy(:,2) - ctr(2), xy(:,1) - ctr(1));
        [~, ord] = sort(theta);
        xy = xy(ord, :);

        pg{k} = polyshape(xy(:,1), xy(:,2), 'Simplify', true);
    end

    pg_union = pg{1};
    pg_intersection = pg{1};

    for k = 2:nContours
        pg_union = union(pg_union, pg{k});
        pg_intersection = intersect(pg_intersection, pg{k});
    end
end