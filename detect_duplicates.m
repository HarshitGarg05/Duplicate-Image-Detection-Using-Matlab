clc;
clear;

folder = 'Test';
TEST = false;

% -------- Thresholds --------
RATIO_THRESH   = 0.85;
SIFT_MATCH_MIN = 6;
RANSAC_THRESH  = 8.0;

% -------- Step 1: Read all image files --------
files = dir(fullfile(folder,'*.*'));
valid_ext = {'.jpg','.jpeg','.png','.JPG','.JPEG','.PNG'};
filtered = [];
for i = 1:length(files)
    [~,~,ext] = fileparts(files(i).name);
    if any(strcmp(ext, valid_ext))
        filtered = [filtered; files(i)];
    end
end
files = filtered;
n = length(files);
fprintf("Total images found: %d\n", n);

% -------- Step 2,3,4: Grayscale + SIFT + Descriptors --------
fprintf("Extracting SIFT features...\n");

gray_imgs  = cell(n,1);
sift_feats = cell(n,1);
sift_vpts  = cell(n,1);

for i = 1:n
    fprintf("  [%d/%d] %s\n", i, n, files(i).name);

    img = imread(fullfile(folder, files(i).name));

    % Step 2: Grayscale
    if size(img,3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end

    % ---- Resize to fixed size → speeds up SIFT significantly ----
    gray = imresize(gray, [512 512]);   % ← KEY speed fix
    gray_imgs{i} = gray;

    % Step 3: Detect SIFT — balanced settings (not too many keypoints)
    pts = detectSIFTFeatures(gray,          ...
          'NumLayersInOctave', 3,            ... % ← back to default (was 5)
          'ContrastThreshold', 0.005);           % ← slight lowering only

    % ---- Cap keypoints to top 500 → avoids massive descriptor matrices ----
    pts = pts.selectStrongest(500);             % ← KEY speed fix

    % Step 4: Extract descriptors
    [feat, vpts]  = extractFeatures(gray, pts);
    sift_feats{i} = feat;
    sift_vpts{i}  = vpts;

    fprintf("    Keypoints used: %d\n", pts.Count);
end

% -------- Suppress RANSAC warning --------
warning('off', 'vision:ransac:maxTrialsReached');

% -------- Duplicate tracking --------
visited         = false(n,1);
group_id        = 1;
total_keep      = 0;
total_delete    = 0;
files_to_delete = {};

% -------- Step 10: All pair comparisons --------
fprintf("\nComparing all image pairs...\n");

for i = 1:n
    fprintf("Processing %d / %d\n", i, n);
    if visited(i), continue; end

    group = i;

    for j = i+1:n
        if visited(j), continue; end

        fprintf("  Comparing: %s  vs  %s\n", files(i).name, files(j).name);

        % ---- Step 5: Compare features ----
        % Approximate is 10x faster than Exhaustive for 500 keypoints
        indexPairs = matchFeatures(sift_feats{i}, sift_feats{j}, ...
                                   'Unique',         true,        ...
                                   'Method',        'Approximate',...  % ← faster
                                   'MatchThreshold', 100,         ...
                                   'MaxRatio',       RATIO_THRESH);

        % ---- Step 6: Count matches ----
        num_matches = size(indexPairs, 1);
        fprintf("    Raw matches: %d\n", num_matches);

        if num_matches < SIFT_MATCH_MIN
            fprintf("    Too few matches. Skipping RANSAC.\n");
            continue;
        end

        mp_i = sift_vpts{i}(indexPairs(:,1));
        mp_j = sift_vpts{j}(indexPairs(:,2));

        if size(mp_i.Location,1) < 3
            fprintf("    Not enough points for RANSAC. Skipping.\n");
            continue;
        end

        % ---- Step 7: RANSAC — reduced trials ----
        try
            [~, inliers] = estimateGeometricTransform2D( ...
                mp_i.Location, mp_j.Location,            ...
                'similarity',                             ...
                'MaxDistance',  RANSAC_THRESH,            ...
                'Confidence',   90,                       ...
                'MaxNumTrials', 1000);                    % ← reduced from 5000
            num_inliers = sum(inliers);
        catch ME
            fprintf("    RANSAC failed: %s\n", ME.message);
            num_inliers = 0;
        end

        fprintf("    RANSAC inliers: %d\n", num_inliers);

        % ---- Step 8: Classify duplicate ----
        if num_inliers >= SIFT_MATCH_MIN
            fprintf("    >>> DUPLICATE DETECTED <<<\n");
            group      = [group j];
            visited(j) = true;

            % ---- Step 9: Display matches ----
            displayMatches(gray_imgs{i}, mp_i,          ...
                           gray_imgs{j}, mp_j,          ...
                           inliers,                     ...
                           files(i).name, files(j).name);
        end
    end

    if length(group) > 1
        fprintf("\nDuplicate Group %d:\n", group_id);
        for k = group
            fprintf("  %s\n", files(k).name);
            visited(k) = true;
        end

        total_keep   = total_keep   + 1;
        total_delete = total_delete + (length(group) - 1);

        fprintf("  KEEP  : %s\n", files(group(1)).name);
        fprintf("  DELETE:\n");
        for k = group(2:end)
            fprintf("    %s\n", files(k).name);
            files_to_delete{end+1} = fullfile(folder, files(k).name);
        end
        group_id = group_id + 1;
    end
end

% -------- Summary --------
fprintf("\n--------------------------------\n");
fprintf("  Duplicate Detection Summary   \n");
fprintf("--------------------------------\n");
fprintf("Total images scanned  : %d\n", n);
fprintf("Duplicate groups found: %d\n", group_id - 1);
fprintf("Images to KEEP        : %d\n", total_keep);
fprintf("Images to DELETE      : %d\n", total_delete);
fprintf("Unique images remain  : %d\n", n - total_delete);
fprintf("--------------------------------\n");

if total_delete == 0
    fprintf("No duplicates found. Nothing to delete.\n");
elseif TEST
    fprintf("\n[TEST MODE] %d file(s) would be deleted.\n", total_delete);
    fprintf("Set TEST = false to actually delete.\n");
else
    fprintf("\nDeleting %d duplicate file(s)...\n", total_delete);
    for k = 1:length(files_to_delete)
        delete(files_to_delete{k});
        fprintf("Deleted: %s\n", files_to_delete{k});
    end
    fprintf("Done.\n");
end

fprintf("\nProgram ended.\n");


%% ================================================================
%  LOCAL FUNCTION: Step 9 — Display matched features
% ================================================================
function displayMatches(gray1, vpts1, gray2, vpts2, inliers, name1, name2)
    figure('Name', sprintf('SIFT Match: %s  vs  %s', name1, name2), ...
           'NumberTitle', 'off');

    showMatchedFeatures(gray1, gray2,      ...
                        vpts1(inliers),    ...
                        vpts2(inliers),    ...
                        'montage',         ...
                        'PlotOptions', {'go','go','g-'});

    title(sprintf('SIFT | RANSAC Inliers: %d  |  %s  vs  %s', ...
                  sum(inliers), name1, name2));
    legend('Inliers img1','Inliers img2');
end 