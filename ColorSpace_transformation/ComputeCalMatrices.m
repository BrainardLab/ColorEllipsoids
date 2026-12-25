function calXforms = ComputeCalMatrices(calDate, varargin)
% Compute and save the color space transformation matrices for one calibration
%
% Syntax:
%    calXforms = ComputeCalMatrices(calDate)
%    calXforms = ComputeCalMatrices('02012026')
%    calXforms = ComputeCalMatrices('02242025', 'whichCal', 'texture_left')
%
% Description:
%    Reads the monitor calibration made on calDate and writes every
%    transformation matrix derived from it into one folder, with the
%    calibration date in every file name:
%
%       <CalMatricesOutputDir>/Output_<calDate>_<whichCal>/
%
%    For the default calibration that is, e.g., Output_02012026_texture_right.
%
%    The calculations are those of three existing scripts, gathered here
%    so that they run from a date and need no editing:
%       t_WFromPlanarGamut.m          - isoluminant plane ("2DW"), DKL, LMS
%       extract_LSisolating_planes.m  - L-S isolating plane ("LSPlane")
%       ComputeTransformMatrices.m    - XYZ; distributed with the published
%                                       2D (02242025) data set, not in this
%                                       repository
%    Those scripts are left as they were; the first two also make the
%    figures, which this function does not.
%
%    Files written, where <tag> is DELL_<calDate>:
%       M_RGBToLMS_<tag>.csv        linear RGB -> LMS cone excitations
%       M_LMSToRGB_<tag>.csv        and back (ambient not included; see below)
%       M_ConeIncToDKL_<tag>.csv    cone increments -> DKL (Lum, L-M, S)
%       M_DKLToConeInc_<tag>.csv    and back
%       M_2DWToRGB_<tag>.csv        isoluminant plane [w1 w2 1]' -> linear RGB
%       M_RGBTo2DW_<tag>.csv        and back
%       M_DKLPlaneTo2DW_<tag>.csv   DKL isoluminant plane [L-M S 1]' -> [w1 w2 1]'
%       M_2DWToDKLPlane_<tag>.csv   and back
%       M_LSPlaneToRGB_<tag>.csv    L-S isolating plane [w1 w2 1]' -> linear RGB
%       M_RGBToLSPlane_<tag>.csv    and back
%       M_RGBToXYZ1931_<tag>.csv    linear RGB -> CIE 1931 XYZ, Y in cd/m2
%       M_XYZ1931ToRGB_<tag>.csv    and back
%       M_LMSToXYZ1931_<tag>.csv    LMS -> CIE 1931 XYZ, for lights this
%       M_XYZ1931ToLMS_<tag>.csv    monitor can make; and back
%       M_RGBToXYZCIEPhys_<tag>.csv the same four for the CIE physiologically
%       M_XYZCIEPhysToRGB_<tag>.csv relevant 2 degree XYZ (T_xyzCIEPhys2),
%       M_LMSToXYZCIEPhys_<tag>.csv Y in cd/m2.  The published 2D set calls
%       M_XYZCIEPhysToLMS_<tag>.csv this observer "XYZCIEPhys".
%       B_monitor_dell_<calDate>.mat
%                                   B_monitor (primary spectra, one per
%                                   column) and Scolor (wavelength sampling)
%       Transformation_btw_color_spaces_<calDate>.mat
%                                   one struct, named after the calibration
%                                   file, holding every quantity computed
%                                   here (fields LSPlane and XYZ have the
%                                   L-S plane and the XYZ matrices)
%
%    "2DW" always means the isoluminant plane through the monitor gray
%    point, with w1 and w2 running over [-1,1] within the gamut.  The plane
%    that holds M cone excitation fixed has the same kind of coordinates
%    but is called "LSPlane" here.  Earlier files for that plane were named
%    M_2DWToRGB_DELL_11172025 (the 10062025 calibration under the date of
%    the experiment that used it); this function never names a file with a
%    date other than that of the calibration.
%
%    Choices carried over from the existing scripts:
%       Cones          Stockman-Sharpe 2 degree (T_cones_ss2).
%       Luminance      CIE physiologically relevant 2 degree observer
%                      (T_xyzCIEPhys2), not CIE 1931.  "Isoluminant" is in
%                      this sense.
%       Background     Linear RGB [0.5 0.5 0.5]', after quantization to
%                      the bit depth used here (14 bits).
%       Ambient        The matrices from RGB do not include the ambient
%                      term.  Excitations are M_RGBToLMS*rgb + ambientLMS,
%                      and likewise for XYZ.  ambientLMS and ambientXYZ
%                      (the latter for the CIEPhys observer) are in the
%                      .mat file.
%       XYZ            The LMS <-> XYZ matrices go through the monitor
%                      primaries (M_LMSToXYZ = M_RGBToXYZ*M_LMSToRGB), so
%                      they are exact for lights the monitor can make. For
%                      1931 they are not a fixed property of the observer.
%       CSV precision  Rounded to 8 decimal places, as the existing files
%                      are, except the XYZ matrices.  Those are written
%                      unrounded (15 significant digits), as in the
%                      published set, because the matrices from XYZ have
%                      entries as small as 5e-5.
%
% Inputs:
%    calDate        - Calibration date as 'MMDDYYYY', e.g. '02012026'.
%                     A calibration file for that date must exist, and the
%                     measurement date recorded inside it must be the same
%                     date.  Otherwise this function throws an error.
%
% Outputs:
%    calXforms      - Struct with the matrices, the names of the files
%                     written, and the full record that is saved in the
%                     Transformation_btw_color_spaces file.
%
% Optional key/value pairs:
%    'whichCal'     - String (default 'texture_right').  Which calibration
%                     of that date to use.  The file read is
%                     DELL_<calDate>_<whichCal>.mat in
%                     <ELPSMaterials>/Calibration.  'texture_right' is the
%                     calibration the experiments use.  The output
%                     folder name always includes <whichCal>.  The file
%                     names include it only when it is not the default,
%                     e.g. M_RGBToLMS_DELL_02242025_texture_left.csv.
%    'outputDir'    - String (default: the ColorEllipsoids preference
%                     'CalMatricesOutputDir').  Folder in which
%                     Output_<calDate>_<whichCal> is made.  It must
%                     already exist.
%    'saveOutput'   - Logical (default true).  If false, compute and
%                     return the matrices without writing anything.
%
% See also: t_WFromPlanarGamut, extract_LSisolating_planes,
%           planeCubeBoundarySample, ComputeDKL_M, LoadCalFile

% History:
%    12/25/26  dhb, claude  Wrote it from t_WFromPlanarGamut.m and
%                           extract_LSisolating_planes.m.
%    12/25/26  dhb, claude  Add the XYZ matrices, 1931 and CIEPhys.

%% Parse input
p = inputParser;
p.FunctionName = mfilename;
isText = @(x) (ischar(x) || (isstring(x) && isscalar(x)));
p.addRequired('calDate', isText);
p.addParameter('whichCal', 'texture_right', isText);
p.addParameter('outputDir', '', isText);
p.addParameter('saveOutput', true, @(x) (islogical(x) && isscalar(x)));
p.parse(calDate, varargin{:});
calDate = char(p.Results.calDate);
whichCal = char(p.Results.whichCal);
outputDir = char(p.Results.outputDir);
saveOutput = p.Results.saveOutput;

%% Fixed choices
monitorName = 'DELL';
defaultWhichCal = 'texture_right';

% Existing calibration files hold one calibration each, and the existing
% script reads the first.
whichCalNumber = 1;

%% The date must be a real date
if (isempty(regexp(calDate, '^\d{8}$', 'once')))
    error('ComputeCalMatrices:badDate', ...
        'calDate must be eight digits, MMDDYYYY (for example ''02012026''). Got ''%s''.', calDate);
end
try
    requestedDate = datetime(calDate, 'InputFormat', 'MMddyyyy');
catch
    error('ComputeCalMatrices:badDate', ...
        '''%s'' is not a date in the form MMDDYYYY.', calDate);
end

%% The date must be that of an actual calibration
%
% First, there has to be a calibration file for it.
calDir = fullfile(getpref('ColorEllipsoids','ELPSMaterials'),'Calibration');
calFileBase = sprintf('%s_%s_%s', monitorName, calDate, whichCal);
calFile = fullfile(calDir, [calFileBase '.mat']);
if (~isfile(calFile))
    candidates = dir(fullfile(calDir, sprintf('%s_*_%s.mat', monitorName, whichCal)));
    tokens = regexp({candidates.name}, ...
        sprintf('^%s_(\\d{8})_%s\\.mat$', monitorName, regexptranslate('escape', whichCal)), ...
        'tokens', 'once');
    tokens = tokens(~cellfun(@isempty, tokens));
    if (isempty(tokens))
        availableStr = 'none';
    else
        availableStr = strjoin(cellfun(@(t) t{1}, tokens, 'UniformOutput', false), ', ');
    end
    error('ComputeCalMatrices:noSuchCalibration', ...
        ['There is no calibration for date %s: file %s.mat is not in\n   %s\n', ...
        'Dates that have a ''%s'' calibration there: %s.'], ...
        calDate, calFileBase, calDir, whichCal, availableStr);
end

% Second, the measurement date recorded inside the file has to agree with
% the date in its name.
[cal, cals] = LoadCalFile([calFileBase '.mat'], whichCalNumber, calDir);
if (isempty(cal))
    error('ComputeCalMatrices:emptyCalibration', ...
        'Could not read a calibration from %s.', calFile);
end
if (numel(cals) > 1)
    warning('ComputeCalMatrices:severalCalibrations', ...
        '%s holds %d calibrations. Using the first, as t_WFromPlanarGamut.m does.', ...
        calFile, numel(cals));
end
recordedDate = localRecordedDate(cal);
if (isnat(recordedDate))
    warning('ComputeCalMatrices:noRecordedDate', ...
        'Could not read the measurement date inside %s, so it was not checked against %s.', ...
        calFile, calDate);
elseif (recordedDate ~= requestedDate)
    error('ComputeCalMatrices:dateMismatch', ...
        ['The calibration in %s\nwas measured on %s, which is not the requested date %s.\n', ...
        'A file may only be labelled with the date of its own calibration.'], ...
        calFile, char(recordedDate, 'MMddyyyy'), calDate);
end

%% Where the output goes
%
% The folder name always says which calibration; the file names say so
% only when it is not the default. Checked before the calculation so that
% a missing folder is reported right away.
if (strcmp(whichCal, defaultWhichCal))
    dateTag = calDate;
else
    dateTag = sprintf('%s_%s', calDate, whichCal);
end
if (saveOutput)
    if (isempty(outputDir))
        if (~ispref('ColorEllipsoids','CalMatricesOutputDir'))
            error('ComputeCalMatrices:noOutputPref', ...
                ['The preference ColorEllipsoids/CalMatricesOutputDir is not set.\n', ...
                'Add it to your local hook (see configuration/ColorEllipsoidsLocalHookTemplate.m)\n', ...
                'and run tbUseProject(''ColorEllipsoids''), or pass ''outputDir''.']);
        end
        outputDir = getpref('ColorEllipsoids','CalMatricesOutputDir');
    end
    if (~isfolder(outputDir))
        error('ComputeCalMatrices:noOutputDir', ...
            'The output folder does not exist:\n   %s\nCreate it, or pass ''outputDir''.', outputDir);
    end
    outputDateDir = fullfile(outputDir, sprintf('Output_%s_%s', calDate, whichCal));
else
    outputDateDir = '';
end

%% Do the calculations
fprintf('ComputeCalMatrices: %s, measured %s\n', calFileBase, char(recordedDate, 'dd-MMM-yyyy'));
record = localIsoluminantPlane(cal, calDate, calFileBase);
record.LSPlane = localLSPlane(record.bgLMS, record.ambientLMS, ...
    record.M_RGBToLMS, record.M_LMSToRGB);
record.XYZ = localXYZ(record.B_monitor, record.Scolor, record.T_xyz, record.M_LMSToRGB);
record.provenance = struct( ...
    'madeBy', mfilename, ...
    'madeOn', char(datetime('now'), 'yyyy-MM-dd HH:mm:ss'), ...
    'calFile', calFile, ...
    'calDate', calDate, ...
    'whichCal', whichCal, ...
    'calMeasuredOn', char(recordedDate, 'dd-MMM-yyyy'));

%% The files, in one list: name, the matrix that goes in it, and the
% number of decimal places to round to ([] means write it unrounded)
fileTag = sprintf('%s_%s', monitorName, dateTag);
nDecimals = 8;
csvFiles = { ...
    sprintf('M_RGBToLMS_%s.csv', fileTag),       record.M_RGBToLMS,            nDecimals; ...
    sprintf('M_LMSToRGB_%s.csv', fileTag),       record.M_LMSToRGB,            nDecimals; ...
    sprintf('M_ConeIncToDKL_%s.csv', fileTag),   record.M_ConeIncToDKL,        nDecimals; ...
    sprintf('M_DKLToConeInc_%s.csv', fileTag),   record.M_DKLToConeInc,        nDecimals; ...
    sprintf('M_2DWToRGB_%s.csv', fileTag),       record.M_2DWToRGB,            nDecimals; ...
    sprintf('M_RGBTo2DW_%s.csv', fileTag),       record.M_RGBTo2DW,            nDecimals; ...
    sprintf('M_DKLPlaneTo2DW_%s.csv', fileTag),  record.M_DKLPlaneTo2DW,       nDecimals; ...
    sprintf('M_2DWToDKLPlane_%s.csv', fileTag),  record.M_2DWToDKLPlane,       nDecimals; ...
    sprintf('M_LSPlaneToRGB_%s.csv', fileTag),   record.LSPlane.M_LSPlaneToRGB, nDecimals; ...
    sprintf('M_RGBToLSPlane_%s.csv', fileTag),   record.LSPlane.M_RGBToLSPlane, nDecimals; ...
    sprintf('M_RGBToXYZ1931_%s.csv', fileTag),   record.XYZ.M_RGBToXYZ1931,    []; ...
    sprintf('M_XYZ1931ToRGB_%s.csv', fileTag),   record.XYZ.M_XYZ1931ToRGB,    []; ...
    sprintf('M_LMSToXYZ1931_%s.csv', fileTag),   record.XYZ.M_LMSToXYZ1931,    []; ...
    sprintf('M_XYZ1931ToLMS_%s.csv', fileTag),   record.XYZ.M_XYZ1931ToLMS,    []; ...
    sprintf('M_RGBToXYZCIEPhys_%s.csv', fileTag),   record.XYZ.M_RGBToXYZCIEPhys,    []; ...
    sprintf('M_XYZCIEPhysToRGB_%s.csv', fileTag),   record.XYZ.M_XYZCIEPhysToRGB,    []; ...
    sprintf('M_LMSToXYZCIEPhys_%s.csv', fileTag),   record.XYZ.M_LMSToXYZCIEPhys,    []; ...
    sprintf('M_XYZCIEPhysToLMS_%s.csv', fileTag),   record.XYZ.M_XYZCIEPhysToLMS,    []};
bMonitorFile = sprintf('B_monitor_%s_%s.mat', lower(monitorName), dateTag);
recordFile = sprintf('Transformation_btw_color_spaces_%s.mat', dateTag);

%% Save
if (saveOutput)
    if (~isfolder(outputDateDir))
        [ok, msg] = mkdir(outputDateDir);
        if (~ok)
            error('ComputeCalMatrices:mkdirFailed', ...
                'Could not create folder %s: %s', outputDateDir, msg);
        end
    end

    % The matrices
    for ii = 1:size(csvFiles,1)
        if (isempty(csvFiles{ii,3}))
            writematrix(csvFiles{ii,2}, fullfile(outputDateDir, csvFiles{ii,1}));
        else
            writematrix(round(csvFiles{ii,2},csvFiles{ii,3}), fullfile(outputDateDir, csvFiles{ii,1}));
        end
    end

    % Monitor primaries.  Same file and variable names that
    % t_WFromPlanarGamut.m uses in its (commented out) save line.
    B_monitor = record.B_monitor;
    Scolor = record.Scolor;
    save(fullfile(outputDateDir, bMonitorFile), 'B_monitor', 'Scolor');

    % The full record, as one struct named after the calibration file.
    toSave = struct();
    toSave.(matlab.lang.makeValidName(calFileBase)) = record;
    save(fullfile(outputDateDir, recordFile), '-struct', 'toSave');

    fprintf('Wrote %d files to\n   %s\n', size(csvFiles,1)+2, outputDateDir);
    writtenFiles = [csvFiles(:,1); {bMonitorFile; recordFile}];
    for ii = 1:numel(writtenFiles)
        fprintf('      %s\n', writtenFiles{ii});
    end
else
    writtenFiles = {};
end

%% Return
calXforms = struct();
calXforms.calDate = calDate;
calXforms.whichCal = whichCal;
calXforms.calFile = calFile;
calXforms.outputDir = outputDateDir;
calXforms.filesWritten = writtenFiles;
calXforms.M_RGBToLMS = record.M_RGBToLMS;
calXforms.M_LMSToRGB = record.M_LMSToRGB;
calXforms.M_ConeIncToDKL = record.M_ConeIncToDKL;
calXforms.M_DKLToConeInc = record.M_DKLToConeInc;
calXforms.M_2DWToRGB = record.M_2DWToRGB;
calXforms.M_RGBTo2DW = record.M_RGBTo2DW;
calXforms.M_DKLPlaneTo2DW = record.M_DKLPlaneTo2DW;
calXforms.M_2DWToDKLPlane = record.M_2DWToDKLPlane;
calXforms.M_LSPlaneToRGB = record.LSPlane.M_LSPlaneToRGB;
calXforms.M_RGBToLSPlane = record.LSPlane.M_RGBToLSPlane;
calXforms.M_RGBToXYZ1931 = record.XYZ.M_RGBToXYZ1931;
calXforms.M_XYZ1931ToRGB = record.XYZ.M_XYZ1931ToRGB;
calXforms.M_LMSToXYZ1931 = record.XYZ.M_LMSToXYZ1931;
calXforms.M_XYZ1931ToLMS = record.XYZ.M_XYZ1931ToLMS;
calXforms.M_RGBToXYZCIEPhys = record.XYZ.M_RGBToXYZCIEPhys;
calXforms.M_XYZCIEPhysToRGB = record.XYZ.M_XYZCIEPhysToRGB;
calXforms.M_LMSToXYZCIEPhys = record.XYZ.M_LMSToXYZCIEPhys;
calXforms.M_XYZCIEPhysToLMS = record.XYZ.M_XYZCIEPhysToLMS;
calXforms.B_monitor = record.B_monitor;
calXforms.Scolor = record.Scolor;
calXforms.record = record;
if (nargout == 0)
    clear calXforms
end

end

%% localRecordedDate
function recordedDate = localRecordedDate(cal)
% The date the calibration was measured, as recorded in the file by the
% calibration routines (cal.describe.date, e.g. '01-Feb-2026  6:27:52 PM').
% Returns NaT if it cannot be read.
recordedDate = NaT;
try
    dayStr = regexp(strtrim(char(cal.describe.date)), '^\d{1,2}-[A-Za-z]{3}-\d{4}', 'match', 'once');
    if (~isempty(dayStr))
        recordedDate = datetime(dayStr, 'InputFormat', 'dd-MMM-yyyy', 'Locale', 'en_US');
    end
catch
    recordedDate = NaT;
end
end

%% localIsoluminantPlane
function record = localIsoluminantPlane(cal, calibration_date, calFileBase) %#ok<INUSD>
% The calculation of t_WFromPlanarGamut.m, without the figures.
%
% Variable names follow that script, because every variable in this
% function is gathered into the returned struct, and that struct is what
% gets saved in Transformation_btw_color_spaces_<date>.mat.  Other code
% reads fields of that file by name (gamut_bg_primary, corner_PointsRGB,
% cornerPointsRGB, bgLMS, ambientLMS, M_RGBToLMS, M_2DWToRGB, ...).

% Parameters
nDeviceBits = 14;       % Need not be the true color depth; can go higher.
whichCones = 'ss2';     % Stockman-Sharpe 2 degree
whichLuminance = 'CIEPhys2'; % CIE physiologically relevant 2 degree
gammaMode = 2;          % Exhaustive search, as used in the experiment
nAngles = 1000;         % Directions in the plane for tracing the gamut
num_grid_pts = 5;       % Reference grid in the plane is 5 by 5 ...
ref_W_1d = linspace(-0.6,0.6,num_grid_pts);   % ... over [-0.6, 0.6]

%% Cone cal object
calObjCones = ObjectToHandleCalOrCalStruct(cal);

% Make the bit depth correct as far as the calibration file goes.
nDeviceLevels = 2^nDeviceBits;
CalibrateFitGamma(calObjCones, nDeviceLevels);
nPrimaries = calObjCones.get('nDevices');
SetGammaMethod(calObjCones,gammaMode);

% Wavelength support
Scolor = calObjCones.get('S');

% Cone fundamentals
coneData = load('T_cones_ss2');
T_cones = SplineCmf(coneData.S_cones_ss2,coneData.T_cones_ss2,Scolor);
SetSensorColorSpace(calObjCones,T_cones,Scolor);

%% XYZ cal object
calObjXYZ = ObjectToHandleCalOrCalStruct(cal);
CalibrateFitGamma(calObjXYZ, nDeviceLevels);
SetGammaMethod(calObjXYZ,gammaMode);

% XYZ, from the CIE physiologically relevant observer.  Luminance, and so
% what "isoluminant" means below, comes from this.
xyzData = load('T_xyzCIEPhys2');
T_xyz = 683*SplineCmf(xyzData.S_xyzCIEPhys2,xyzData.T_xyzCIEPhys2,Scolor);
T_Y = T_xyz(2,:);
SetSensorColorSpace(calObjXYZ,T_xyz,Scolor);

% Monitor primaries, and LMS <-> RGB
B_monitor = calObjXYZ.cal.P_device;
M_RGBToLMS = T_cones*B_monitor;
M_LMSToRGB = inv(M_RGBToLMS);

% Ambient
ambientLMS = SettingsToSensor(calObjCones,[0 0 0]');
ambientXYZ = SettingsToSensor(calObjXYZ,[0 0 0]');

%% Background, taking quantization into account
bgPrimary = SettingsToPrimary(calObjCones,PrimaryToSettings(calObjCones,[0.5 0.5 0.5]'));
bgXYZ = PrimaryToSensor(calObjXYZ,bgPrimary);
bgxyY = XYZToxyY(bgXYZ);
bgLMS = PrimaryToSensor(calObjCones,bgPrimary);

%% Basic transformation matrices.  ComputeDKL_M() does the work.
%
% Matrix between incremental cone coordinates and DKL coordinates
% (Lum, RG, S).
[M_ConeIncToDKL,~] = ComputeDKL_M(bgLMS,T_cones,T_Y);
M_DKLToConeInc = inv(M_ConeIncToDKL);

% Cone increment to cone contrast and back
M_ConeContrastToConeInc = diag(bgLMS);
M_ConeIncToConeContrast = diag(1./bgLMS);

%% Incremental cone directions corresponding to the DKL directions
%
% These should have unit pooled cone contrast, the way that the matrix is
% scaled by ComputeDKL_M.
lumConeInc = M_DKLToConeInc*[1 0 0]';
rgConeInc = M_DKLToConeInc*[0 1 0]';
sConeInc = M_DKLToConeInc*[0 0 1]';
lumPooled = norm(lumConeInc ./ bgLMS);
rgPooled = norm(rgConeInc ./ bgLMS);
sPooled = norm(sConeInc ./ bgLMS);

%% Trace the edge of the gamut within the isoluminant plane
%
% Find the maximum in-gamut contrast for a set of directions in the DKL
% isoluminant plane.
[gamutSettings, gamutLMS, gamutContrast, gamutDKL] = deal(NaN(3, nAngles));
vectorLengthGamutContrast = NaN(1, nAngles);
theAngles = linspace(0,2*pi,nAngles);
gamut_bg_primary = NaN(3, nAngles);
for aa = 1:nAngles
    % Unit vector at the specified angle
    targetDKLDir = [0 cos(theAngles(aa)) sin(theAngles(aa))]';

    % Convert from DKL to cone contrast to cone excitation direction.
    % Length does not matter here; the maximization below handles it.
    theLMSExcitations = ContrastToExcitation(M_ConeIncToConeContrast*...
        M_DKLToConeInc*targetDKLDir,bgLMS);

    % Convert to the desired direction in primary space. Adding and
    % subtracting the background handles the ambient correctly.
    thePrimaryDir = SensorToPrimary(calObjCones,theLMSExcitations) - ...
        SensorToPrimary(calObjCones,bgLMS);

    % Find out how far we can go in the desired direction and scale by
    % that amount.
    [~,sPos] = MaximizeGamutContrast(thePrimaryDir,bgPrimary);
    gamutPrimaryDir = sPos*thePrimaryDir;
    if (any(gamutPrimaryDir+bgPrimary < -1e-3) || any(gamutPrimaryDir+bgPrimary > 1+1e-3))
        error('ComputeCalMatrices:outOfGamut', 'Somehow primaries got too far out of gamut');
    end
    gamutDevPos1 = abs(gamutPrimaryDir+bgPrimary - 1);
    gamutDevNeg1 = abs(gamutPrimaryDir+bgPrimary);
    gamutDevPos2 = abs(-gamutPrimaryDir+bgPrimary - 1);
    gamutDevNeg2 = abs(-gamutPrimaryDir+bgPrimary);
    gamutDev = min([gamutDevPos1 gamutDevNeg1 gamutDevPos2 gamutDevNeg2]);
    if (gamutDev > 1e-3)
        error('ComputeCalMatrices:notAtGamutEdge', 'Did not get primaries close enough to gamut edge');
    end

    % Settings that as closely as possible approximate what we want.
    gamut_bg_primary(:,aa) = gamutPrimaryDir + bgPrimary;
    [gamutSettings(:,aa),badIndex] = PrimaryToSettings(calObjCones,...
        gamut_bg_primary(:,aa));
    if (any(badIndex))
        error('ComputeCalMatrices:outOfGamut', 'Somehow settings got out of gamut');
    end

    % Cone excitations for those settings, then contrast and DKL.
    gamutLMS(:,aa) = SettingsToSensor(calObjCones,gamutSettings(:,aa));
    gamutContrast(:,aa) = ExcitationToContrast(gamutLMS(:,aa),bgLMS);
    gamutDKL(:,aa) = M_ConeIncToDKL*M_ConeContrastToConeInc*gamutContrast(:,aa);
    vectorLengthGamutContrast(aa) = norm(gamutContrast(:,aa));
end
gamutDKLPlane = gamutDKL(2:3,:);

%% Find the corners of the in-gamut region of the plane
%
% The corners are where the plane crosses an edge of the RGB cube.  Here
% are the twelve edges.
theGamutLineSegmentsPrimary = {[ [0 0 0]' [1 0 0]' ] ...
                               [ [0 0 0]' [0 1 0]' ] ...
                               [ [0 0 0]' [0 0 1]' ] ...
                               [ [1 0 0]' [1 1 0]' ] ...
                               [ [1 0 0]' [1 0 1]' ] ...
                               [ [0 1 0]' [1 1 0]' ] ...
                               [ [0 1 0]' [0 1 1]' ] ...
                               [ [0 0 1]' [1 0 1]' ] ...
                               [ [0 0 1]' [0 1 1]' ] ...
                               [ [1 1 0]' [1 1 1]' ] ...
                               [ [0 1 1]' [1 1 1]' ] ...
                               [ [1 0 1]' [1 1 1]' ] ...
                               };
numLineSeg = length(theGamutLineSegmentsPrimary);

% Convert each edge into DKL
[theGamutLineSegmentsLMS, theGamutLineSegmentsContrast, theGamutLineSegmentsDKL] = ...
    deal(cell(1, numLineSeg));
for ll = 1:numLineSeg
    theGamutLineSegmentsLMS{ll} = PrimaryToSensor(calObjCones,theGamutLineSegmentsPrimary{ll});
    theGamutLineSegmentsContrast{ll} = ExcitationToContrast(theGamutLineSegmentsLMS{ll},bgLMS);
    theGamutLineSegmentsDKL{ll} = M_ConeIncToDKL*M_ConeContrastToConeInc*theGamutLineSegmentsContrast{ll};
end

% The plane to intersect with the edges
bgDKL = [0 0 0]';
planeBasisDKL = [ [0 1 0]' [0 0 1]' ];

% Intersect the plane with each edge. This is a set of linear equations
% for each edge, followed by a check that the intersection lies between
% the two ends of the edge.
lineSegmentFactor = NaN(1, numLineSeg);
corner = false(1, numLineSeg);
[intersectingPoints, intersectingPoints1] = deal(NaN(3, numLineSeg));
for ll = 1:numLineSeg
    lineSegmentBase = theGamutLineSegmentsDKL{ll}(:,1);
    lineSegmentDelta = theGamutLineSegmentsDKL{ll}(:,2) - theGamutLineSegmentsDKL{ll}(:,1);
    lhs = [planeBasisDKL -lineSegmentDelta];
    rhs =  lineSegmentBase - bgDKL;
    intersectionVector = lhs\rhs;
    lineSegmentFactor(ll) = intersectionVector(3);

    % Two ways of computing the intersecting point, which should agree.
    intersectingPoints(:,ll) = planeBasisDKL*intersectionVector(1:2) + bgDKL;
    intersectingPoints1(:,ll) = lineSegmentBase + lineSegmentFactor(ll)*lineSegmentDelta;
    corner(ll) = (lineSegmentFactor(ll) >= 0 && lineSegmentFactor(ll) <= 1);
end

%% Corner coordinates
%
% DKL coordinates are ordered Lum, L-M, S.
cornerIndices = find(corner);
numCorners = length(cornerIndices);
if (numCorners ~= 4)
    error('ComputeCalMatrices:notFourCorners', ...
        ['The isoluminant plane crosses %d edges of the RGB cube, not 4, so the\n', ...
        'in-gamut region is not four sided and 2DW coordinates are not defined for it.'], numCorners);
end
cornerPointsDKLPlane = intersectingPoints1(2:3,cornerIndices);

% Corners in RGB, first way: the traced gamut points nearest the corners.
DKL_diff_val = arrayfun(@(idx) sum(abs(cornerPointsDKLPlane(:,idx) - gamutDKL(2:3,:))),...
    1:numCorners, 'UniformOutput', false);
angleIndices = arrayfun(@(idx) find(DKL_diff_val{idx} == min(DKL_diff_val{idx}), 1, 'first'),...
    1:numCorners);
cornerPointsRGB = gamut_bg_primary(:, angleIndices);

% Corners in RGB, second way: through the color spaces from DKL to RGB.
% The ambient has to be subtracted from the excitations before M_LMSToRGB.
corner_DKLDir = vertcat(zeros(1,numCorners),cornerPointsDKLPlane)';
corner_theLMSExcitations_temp = arrayfun(@(idx) ContrastToExcitation(M_ConeIncToConeContrast*...
    M_DKLToConeInc*corner_DKLDir(idx,:)',bgLMS), 1:numCorners,'UniformOutput', false);
corner_theLMSExcitations = cell2mat(corner_theLMSExcitations_temp);
corner_PointsRGB = M_LMSToRGB*(corner_theLMSExcitations - ambientLMS);

%% Transformation from the DKL plane to 2DW
%
% Target corners have to be in the same order as the source corners. The
% order is: bottom left, bottom right, top left, top right. That the
% corners come out of the edge list above in this order is checked further
% down, where the 2DW convention is tested on the finished matrix.
bgDKLPlane = bgDKL(2:3);
sourceCorners = cornerPointsDKLPlane'-bgDKLPlane';
targetCorners = [ [-1 -1]' [1 -1]' [-1 1]' [1 1]' ];
tform_DKLPlaneTo2DW = fitgeotform2d(sourceCorners, targetCorners',"projective");
M_DKLPlaneTo2DW = tform_DKLPlaneTo2DW.A;

% The matrix is 3 by 3 and acts on [L-M S 1]'. Divide by the third
% coordinate after applying it.
cornerPoints2DW_temp = M_DKLPlaneTo2DW*vertcat(sourceCorners', ones(1,numCorners));
cornerPoints2DW = cornerPoints2DW_temp(1:2,:) ./ cornerPoints2DW_temp(3,:);

% The same for all the points along the edge of the gamut
gamut2DW_temp = M_DKLPlaneTo2DW*vertcat(gamutDKLPlane-bgDKLPlane,ones(1,nAngles));
gamut2DW = gamut2DW_temp(1:2,:)./gamut2DW_temp(3,:);

%% Reference grid in the plane, taken back to DKL and then to RGB
[ref_W_x, ref_W_y] = meshgrid(ref_W_1d, ref_W_1d);
nRef = length(ref_W_x(:));
ref_W = [ref_W_x(:), ref_W_y(:)];
ref_W_ext = [ref_W, ones(nRef,1)]';
M_2DWToDKLPlane = inv(M_DKLPlaneTo2DW);
ref_dkl = M_2DWToDKLPlane*ref_W_ext;
ref_dkl_norm = ref_dkl(1:2,:)./ref_dkl(3,:);
ref_dkl_ext = vertcat(bgDKL(1).*ones(1,nRef),ref_dkl_norm);
ref_theLMSExcitations = arrayfun(@(idx) ContrastToExcitation(M_ConeIncToConeContrast*...
    M_DKLToConeInc*ref_dkl_ext(:,idx),bgLMS), 1:nRef,'UniformOutput', false);
ref_rgb = M_LMSToRGB*(cell2mat(ref_theLMSExcitations) - ambientLMS);

%% Check that the grid really is isoluminant
lum_check = T_Y * (B_monitor * ref_rgb);
if (max(abs(lum_check - mean(lum_check))) > 1e-6*mean(lum_check))
    error('ComputeCalMatrices:notIsoluminant', 'The reference grid is not on an isoluminant plane.');
end

%% 2DW <-> RGB
%
% One matrix that goes from [w1 w2 1]' to linear RGB without the steps
% above, fit to the reference grid.
M_2DWToRGB = ref_rgb * pinv(ref_W_ext);
M_RGBTo2DW = inv(M_2DWToRGB);
ref_rgb_check = M_2DWToRGB * ref_W_ext;
ref_W_ext_check = M_RGBTo2DW * ref_rgb;
if (max(abs(ref_rgb_check(:) - ref_rgb(:))) > 1e-6 || ...
        max(abs(ref_W_ext_check(:) - ref_W_ext(:))) > 1e-6)
    error('ComputeCalMatrices:badPlaneFit', ...
        'The matrix between 2DW and RGB does not reproduce the reference grid.');
end

% The 2DW convention: w1 runs with R and w2 with B, each over the full
% range of that primary, so that R = 0.5*w1 + 0.5 and B = 0.5*w2 + 0.5,
% and G is whatever keeps luminance constant. If the corners had come out
% in a different order, or the plane crossed other edges of the cube, the
% matrix would not have this form.
conventionRows = [0.5 0 0.5; 0 0.5 0.5];
if (max(abs(M_2DWToRGB([1 3],:) - conventionRows), [], 'all') > 1e-3)
    error('ComputeCalMatrices:not2DWConvention', ...
        ['M_2DWToRGB does not have the 2DW form (R = 0.5*w1 + 0.5, B = 0.5*w2 + 0.5).\n', ...
        'Its R and B rows are [%s] and [%s].'], ...
        num2str(M_2DWToRGB(1,:),' %0.5f'), num2str(M_2DWToRGB(3,:),' %0.5f'));
end

%% Gather every variable above into the record
recordVarNames = who;
record = struct();
for ii = 1:numel(recordVarNames)
    record.(recordVarNames{ii}) = eval(recordVarNames{ii});
end
record = rmfield(record, intersect(fieldnames(record), {'aa','ll','conventionRows'}));

end

%% localLSPlane
function LSPlane = localLSPlane(bgLMS, ambientLMS, M_RGBToLMS, M_LMSToRGB)
% The calculation of extract_LSisolating_planes.m, without the figures.
%
% Builds the plane through the background that holds M cone excitation
% fixed (L and S vary), finds where it leaves the RGB cube, and puts
% [-1,1] x [-1,1] coordinates on the in-gamut region.

% The plane, and which RGB dimensions its corners are found in
isolatingPlane = 'LS';
isolatingDims = [1,3];      % Corners are at the extremes of R and B
silencingDim = 2;           % M cone contrast is zero throughout

% Three points in cone contrast that lie in the plane, one per row
% [L M S]: the background, an L-only step and an S-only step.
P_cc = [0,    0,   0; ...
        0.15, 0,   0; ...
        0,    0,   0.15];

% Cone contrast -> LMS -> RGB. Ambient is subtracted for the device model.
LMS_3d = ContrastToExcitation(P_cc', bgLMS) - ambientLMS;
Pts_RGB = (M_LMSToRGB * LMS_3d).';

% Check: back to cone contrast, where M should be zero
Pts_LMS = M_RGBToLMS * Pts_RGB' + ambientLMS;
Pts_coneContrast = ExcitationToContrast(Pts_LMS, bgLMS);
if (max(abs(Pts_coneContrast(silencingDim,:))) > 1e-4)
    error('ComputeCalMatrices:MConeNotSilenced', ...
        'M cone contrast is not zero on the L-S isolating plane.');
end
if (any(Pts_RGB(:) <= 0 | Pts_RGB(:) >= 1))
    error('ComputeCalMatrices:LSPointsOutOfGamut', ...
        'The three points that define the L-S isolating plane are not all inside the gamut.');
end
Pts_LMS = Pts_LMS';
Pts_coneContrast = Pts_coneContrast';

% Trace where the plane leaves the RGB cube, and take the four corners.
% The plane is given by a point in it and two vectors that span it.
Pts_RGB_mean = mean(Pts_RGB, 1);
[inGamut_Pts_RGB, corner_Pts_RGB, e1, e2] = planeCubeBoundarySample( ...
    Pts_RGB(2,:) - Pts_RGB_mean, ...
    Pts_RGB(3,:) - Pts_RGB_mean, ...
    Pts_RGB_mean, ...
    'intersectionDims', isolatingDims);

% Plane coordinates of the four corners, [w1 w2 1], in the order that
% planeCubeBoundarySample returns them.
corner_Pts_LSPlane = [-1, -1, 1; ...
                      -1,  1, 1; ...
                       1,  1, 1; ...
                       1, -1, 1];

% Solve corner_Pts_RGB' = M_LSPlaneToRGB * corner_Pts_LSPlane'
M_LSPlaneToRGB = corner_Pts_RGB' * pinv(corner_Pts_LSPlane');
M_RGBToLSPlane = inv(M_LSPlaneToRGB);
if (max(abs(M_LSPlaneToRGB * corner_Pts_LSPlane' - corner_Pts_RGB'), [], 'all') > 1e-4)
    error('ComputeCalMatrices:badLSPlaneFit', ...
        'The matrix between LSPlane and RGB does not reproduce the corners.');
end

% Cone excitations and contrasts at the corners
corner_Pts_LMS = M_RGBToLMS * corner_Pts_RGB' + ambientLMS;
corner_Pts_coneContrast = ExcitationToContrast(corner_Pts_LMS, bgLMS);

% Return. The traced boundary has a million points; keep every 1000th.
inGamut_Pts_RGB = inGamut_Pts_RGB(1:1000:end,:);
LSPlane = struct( ...
    'isolatingPlane', isolatingPlane, ...
    'isolatingDims', isolatingDims, ...
    'silencingDim', silencingDim, ...
    'P_cc', P_cc, ...
    'Pts_RGB', Pts_RGB, ...
    'Pts_LMS', Pts_LMS, ...
    'Pts_coneContrast', Pts_coneContrast, ...
    'inGamut_Pts_RGB', inGamut_Pts_RGB, ...
    'corner_Pts_RGB', corner_Pts_RGB, ...
    'corner_Pts_LSPlane', corner_Pts_LSPlane, ...
    'corner_Pts_LMS', corner_Pts_LMS, ...
    'corner_Pts_coneContrast', corner_Pts_coneContrast, ...
    'e1', e1, ...
    'e2', e2, ...
    'M_LSPlaneToRGB', M_LSPlaneToRGB, ...
    'M_RGBToLSPlane', M_RGBToLSPlane);

end

%% localXYZ
function XYZ = localXYZ(B_monitor, Scolor, T_xyzCIEPhys, M_LMSToRGB)
% The calculation of ComputeTransformMatrices.m, the script distributed
% with the published 2D data set: matrices to and from XYZ, for the CIE
% 1931 observer and for the CIE physiologically relevant 2 degree observer
% (T_xyzCIEPhys2; "CIEPhys" in the file names, "2015" in the published set).
%
% Both sets of color matching functions are scaled by 683, so that Y is in
% cd/m2 when B_monitor is in the units of the calibration.
%
% T_xyzCIEPhys is passed in. It is the T_xyz of localIsoluminantPlane, so the
% Y row of M_RGBToXYZCIEPhys is the luminance that defines the isoluminant
% plane.

% CIE 1931
xyz1931Data = load('T_xyz1931');
T_xyz1931 = SplineCmf(xyz1931Data.S_xyz1931,683*xyz1931Data.T_xyz1931,Scolor);
M_RGBToXYZ1931 = T_xyz1931*B_monitor;
M_XYZ1931ToRGB = inv(M_RGBToXYZ1931);

% CIE physiologically relevant
M_RGBToXYZCIEPhys = T_xyzCIEPhys*B_monitor;
M_XYZCIEPhysToRGB = inv(M_RGBToXYZCIEPhys);

% LMS <-> XYZ. These go through the monitor primaries, so they are exact
% for lights the monitor can make.
M_LMSToXYZ1931 = M_RGBToXYZ1931*M_LMSToRGB;
M_XYZ1931ToLMS = inv(M_LMSToXYZ1931);
M_LMSToXYZCIEPhys = M_RGBToXYZCIEPhys*M_LMSToRGB;
M_XYZCIEPhysToLMS = inv(M_LMSToXYZCIEPhys);

XYZ = struct( ...
    'T_xyz1931', T_xyz1931, ...
    'T_xyzCIEPhys', T_xyzCIEPhys, ...
    'M_RGBToXYZ1931', M_RGBToXYZ1931, ...
    'M_XYZ1931ToRGB', M_XYZ1931ToRGB, ...
    'M_LMSToXYZ1931', M_LMSToXYZ1931, ...
    'M_XYZ1931ToLMS', M_XYZ1931ToLMS, ...
    'M_RGBToXYZCIEPhys', M_RGBToXYZCIEPhys, ...
    'M_XYZCIEPhysToRGB', M_XYZCIEPhysToRGB, ...
    'M_LMSToXYZCIEPhys', M_LMSToXYZCIEPhys, ...
    'M_XYZCIEPhysToLMS', M_XYZCIEPhysToLMS);

end
