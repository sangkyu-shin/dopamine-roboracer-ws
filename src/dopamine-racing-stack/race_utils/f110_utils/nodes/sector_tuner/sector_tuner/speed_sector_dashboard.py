#!/usr/bin/env python3
"""Qt dashboard for live speed-sector tuning on a running race stack."""

import math
import sys
import threading

import numpy as np
import rclpy
from f110_msgs.msg import WpntArray
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from nav_msgs.msg import Odometry
from python_qt_binding.QtCore import QTimer, Qt
from python_qt_binding.QtWidgets import (
    QApplication,
    QCheckBox,
    QAbstractItemView,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from rcl_interfaces.msg import ParameterEvent
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.parameter_client import AsyncParameterClient


def parse_clearances(text):
    """Return canonical comma-separated non-negative clearance values."""
    values = []
    for token in str(text).split(','):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"'{token}' is not a number") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("clearances must be finite and non-negative")
        values.append(value)
    if not values:
        raise ValueError("enter at least one clearance")
    return ','.join(f'{value:g}' for value in values)


def sector_for_index(index, sectors):
    for sector_index, sector in enumerate(sectors):
        if sector['start'] <= index <= sector['end']:
            return sector_index
    return None


class DashboardRosNode(Node):
    """ROS bridge kept separate from Qt widgets for thread-safe operation."""

    def __init__(self):
        super().__init__('speed_sector_dashboard')
        self._lock = threading.Lock()
        self._params = {}
        self._base_waypoints = None
        self._scaled_waypoints = None
        self._ego_xy = None
        self._revision = 0
        self._parameter_revision = 0
        self._status = 'Waiting for /speed_sector_tuner...'
        self._refresh_in_progress = False

        self.param_client = AsyncParameterClient(self, '/speed_sector_tuner')
        self.create_subscription(WpntArray, '/global_waypoints', self._base_cb, 10)
        self.create_subscription(WpntArray, '/global_waypoints_scaled', self._scaled_cb, 10)
        self.create_subscription(Odometry, '/car_state/odom', self._odom_cb, 10)
        self.create_subscription(ParameterEvent, '/parameter_events', self._parameter_event_cb, 10)

    @staticmethod
    def _waypoint_array(msg):
        return np.asarray(
            [(wp.x_m, wp.y_m, wp.s_m, wp.vx_mps) for wp in msg.wpnts],
            dtype=float,
        )

    def _base_cb(self, msg):
        with self._lock:
            self._base_waypoints = self._waypoint_array(msg)
            self._revision += 1

    def _scaled_cb(self, msg):
        with self._lock:
            self._scaled_waypoints = self._waypoint_array(msg)
            self._revision += 1

    def _odom_cb(self, msg):
        with self._lock:
            self._ego_xy = np.asarray(
                [msg.pose.pose.position.x, msg.pose.pose.position.y], dtype=float
            )
            self._revision += 1

    def _parameter_event_cb(self, event):
        if event.node.rstrip('/') == '/speed_sector_tuner':
            self.request_refresh()

    def request_refresh(self):
        with self._lock:
            if self._refresh_in_progress:
                return
            self._refresh_in_progress = True
        if not self.param_client.services_are_ready():
            with self._lock:
                self._refresh_in_progress = False
                self._status = 'Disconnected: /speed_sector_tuner parameter services unavailable'
            return
        future = self.param_client.list_parameters([], 10)
        future.add_done_callback(self._listed_parameters)

    def _listed_parameters(self, future):
        try:
            names = [
                name for name in future.result().result.names
                if name in (
                    'global_limit', 'n_sectors', 'save_params',
                    'smoothing_enabled', 'transition_distance_m',
                )
                or name.startswith('Sector')
            ]
            get_future = self.param_client.get_parameters(names)
            get_future.add_done_callback(lambda done: self._received_parameters(done, names))
        except Exception as exc:
            with self._lock:
                self._refresh_in_progress = False
                self._status = f'Parameter refresh failed: {exc}'

    def _received_parameters(self, future, names):
        try:
            values = [parameter_value_to_python(value) for value in future.result().values]
            with self._lock:
                self._params = dict(zip(names, values))
                self._refresh_in_progress = False
                self._status = 'Connected: runtime parameters loaded'
                self._parameter_revision += 1
                self._revision += 1
        except Exception as exc:
            with self._lock:
                self._refresh_in_progress = False
                self._status = f'Parameter refresh failed: {exc}'

    def set_runtime_parameters(self, values):
        if not self.param_client.services_are_ready():
            with self._lock:
                self._status = 'Apply failed: /speed_sector_tuner is disconnected'
            return
        parameters = [Parameter(name=name, value=value) for name, value in values.items()]
        future = self.param_client.set_parameters_atomically(parameters)
        future.add_done_callback(self._parameters_set)

    def _parameters_set(self, future):
        try:
            result = future.result().result
            with self._lock:
                self._status = (
                    'Runtime values applied' if result.successful
                    else f'Apply rejected: {result.reason}'
                )
            if result.successful:
                self.request_refresh()
        except Exception as exc:
            with self._lock:
                self._status = f'Apply failed: {exc}'

    def save_yaml(self):
        self.set_runtime_parameters({'save_params': True})

    def snapshot(self):
        with self._lock:
            return {
                'params': dict(self._params),
                'base': None if self._base_waypoints is None else self._base_waypoints.copy(),
                'scaled': (
                    None if self._scaled_waypoints is None else self._scaled_waypoints.copy()
                ),
                'ego': None if self._ego_xy is None else self._ego_xy.copy(),
                'revision': self._revision,
                'parameter_revision': self._parameter_revision,
                'status': self._status,
            }


class SpeedSectorDashboard(QMainWindow):
    def __init__(self, ros_node):
        super().__init__()
        self.ros_node = ros_node
        self.setWindowTitle('DOPAMINE Speed Sector Dashboard')
        self.resize(1450, 850)
        self._last_revision = -1
        self._last_parameter_revision = -1
        self._refresh_ticks = 0
        self._loaded_sector_count = -1
        self._runtime_baseline = None
        self._selected_sector = None

        self.figure = Figure(figsize=(9, 7), tight_layout=True)
        self.track_axis = self.figure.add_subplot(211)
        self.speed_axis = self.figure.add_subplot(212)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect('button_press_event', self._track_clicked)

        self.global_limit = QDoubleSpinBox()
        self.global_limit.setRange(0.0, 2.0)
        self.global_limit.setDecimals(2)
        self.global_limit.setSingleStep(0.05)

        self.smoothing_enabled = QCheckBox('Distance-based speed smoothing')
        self.transition_distance = QDoubleSpinBox()
        self.transition_distance.setRange(0.1, 20.0)
        self.transition_distance.setDecimals(1)
        self.transition_distance.setSingleStep(0.5)
        self.transition_distance.setSuffix(' m')

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            'Sector', 'Start', 'End', 'Scaling',
            'Score candidate clearances [m]', 'Only FTG', 'No FTG',
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        self.status_label = QLabel('Starting...')
        self.status_label.setWordWrap(True)
        self.current_sector_label = QLabel('Current sector: --')

        refresh_button = QPushButton('Refresh')
        refresh_button.clicked.connect(self.ros_node.request_refresh)
        apply_selected_button = QPushButton('Apply selected')
        apply_selected_button.clicked.connect(self._apply_selected)
        apply_all_button = QPushButton('Apply all')
        apply_all_button.clicked.connect(self._apply_all)
        restore_button = QPushButton('Restore session start')
        restore_button.clicked.connect(self._restore)
        save_button = QPushButton('Save YAML')
        save_button.clicked.connect(self._save_yaml)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        limit_row = QHBoxLayout()
        limit_row.addWidget(QLabel('Global limit'))
        limit_row.addWidget(self.global_limit)
        controls_layout.addLayout(limit_row)
        smoothing_row = QHBoxLayout()
        smoothing_row.addWidget(self.smoothing_enabled)
        smoothing_row.addWidget(QLabel('Transition distance'))
        smoothing_row.addWidget(self.transition_distance)
        controls_layout.addLayout(smoothing_row)
        controls_layout.addWidget(self.current_sector_label)
        controls_layout.addWidget(self.table, 1)
        button_row = QHBoxLayout()
        for button in (
            refresh_button, apply_selected_button, apply_all_button,
            restore_button, save_button,
        ):
            button_row.addWidget(button)
        controls_layout.addLayout(button_row)
        controls_layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(controls)
        splitter.setSizes([900, 550])
        self.setCentralWidget(splitter)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_ui)
        self.timer.start(250)
        self.ros_node.request_refresh()

    @staticmethod
    def _item(value, editable=False):
        item = QTableWidgetItem(str(value))
        if not editable:
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        return item

    def _sectors_from_params(self, params):
        sectors = []
        for index in range(int(params.get('n_sectors', 0))):
            prefix = f'Sector{index}.'
            sectors.append({
                'start': int(params.get(prefix + 'start', 0)),
                'end': int(params.get(prefix + 'end', 0)),
                'scaling': float(params.get(prefix + 'scaling', 1.0)),
                'score_candidate_clearances': str(
                    params.get(prefix + 'score_candidate_clearances', '')
                ),
                'only_FTG': bool(params.get(prefix + 'only_FTG', False)),
                'no_FTG': bool(params.get(prefix + 'no_FTG', False)),
            })
        return sectors

    def _load_table(self, params):
        sectors = self._sectors_from_params(params)
        selected = self._selected_sector
        self.table.blockSignals(True)
        self.table.setRowCount(len(sectors))
        for index, sector in enumerate(sectors):
            self.table.setItem(index, 0, self._item(index))
            self.table.setItem(index, 1, self._item(sector['start']))
            self.table.setItem(index, 2, self._item(sector['end']))
            scaling = QDoubleSpinBox()
            scaling.setRange(0.0, 2.0)
            scaling.setDecimals(2)
            scaling.setSingleStep(0.05)
            scaling.setValue(sector['scaling'])
            self.table.setCellWidget(index, 3, scaling)
            clearances = QLineEdit(sector['score_candidate_clearances'])
            clearances.setPlaceholderText('e.g. 0.4,0.5,0.6')
            self.table.setCellWidget(index, 4, clearances)
            self.table.setItem(index, 5, self._item(sector['only_FTG']))
            self.table.setItem(index, 6, self._item(sector['no_FTG']))
        self.table.blockSignals(False)
        self.global_limit.setValue(float(params.get('global_limit', 1.0)))
        self.smoothing_enabled.setChecked(
            bool(params.get('smoothing_enabled', False))
        )
        self.transition_distance.setValue(
            float(params.get('transition_distance_m', 4.0))
        )
        self._loaded_sector_count = len(sectors)
        if selected is not None and selected < len(sectors):
            self.table.selectRow(selected)

    def _row_values(self, row):
        values = {
            f'Sector{row}.scaling': float(self.table.cellWidget(row, 3).value()),
        }
        clearance_text = self.table.cellWidget(row, 4).text().strip()
        if clearance_text:
            values[f'Sector{row}.score_candidate_clearances'] = parse_clearances(
                clearance_text
            )
        return values

    def _collect_values(self, selected_only=False):
        values = {
            'global_limit': float(self.global_limit.value()),
            'smoothing_enabled': bool(self.smoothing_enabled.isChecked()),
            'transition_distance_m': float(self.transition_distance.value()),
        }
        rows = [self._selected_sector] if selected_only else range(self.table.rowCount())
        for row in rows:
            if row is not None:
                values.update(self._row_values(row))
        return values

    def _confirm_increase(self, values, params):
        increases = []
        for name, value in values.items():
            if name == 'global_limit' or name.endswith('.scaling'):
                previous = float(params.get(name, value))
                if value > previous + 1e-9:
                    increases.append(f'{name}: {previous:.2f} -> {value:.2f}')
        if not increases:
            return True
        answer = QMessageBox.warning(
            self,
            'Confirm live speed increase',
            'The following values increase live target speed:\n\n'
            + '\n'.join(increases)
            + '\n\nApply while the car is in a safe test condition?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _apply(self, selected_only):
        snapshot = self.ros_node.snapshot()
        try:
            values = self._collect_values(selected_only)
        except ValueError as exc:
            QMessageBox.critical(self, 'Invalid clearance list', str(exc))
            return
        if self._confirm_increase(values, snapshot['params']):
            self.ros_node.set_runtime_parameters(values)

    def _apply_selected(self):
        if self._selected_sector is None:
            QMessageBox.information(self, 'Select a sector', 'Select one sector first.')
            return
        self._apply(True)

    def _apply_all(self):
        self._apply(False)

    def _restore(self):
        if not self._runtime_baseline:
            return
        values = {
            name: value for name, value in self._runtime_baseline.items()
            if name in (
                'global_limit', 'smoothing_enabled', 'transition_distance_m'
            )
            or name.endswith('.scaling')
            or name.endswith('.score_candidate_clearances')
        }
        self.ros_node.set_runtime_parameters(values)

    def _save_yaml(self):
        answer = QMessageBox.question(
            self,
            'Save current runtime values',
            'Write the currently applied values to the active map speed_scaling.yaml?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.ros_node.save_yaml()

    def _selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        self._selected_sector = rows[0].row() if rows else None
        self._last_revision = -1

    def _track_clicked(self, event):
        if event.inaxes != self.track_axis or event.xdata is None or event.ydata is None:
            return
        snapshot = self.ros_node.snapshot()
        base = snapshot['base']
        if base is None or not len(base):
            return
        index = int(np.argmin(np.square(base[:, 0] - event.xdata) + np.square(base[:, 1] - event.ydata)))
        sector = sector_for_index(index, self._sectors_from_params(snapshot['params']))
        if sector is not None:
            self.table.selectRow(sector)

    def _draw_plot(self, snapshot):
        self.track_axis.clear()
        self.speed_axis.clear()
        base = snapshot['base']
        scaled = snapshot['scaled']
        params = snapshot['params']
        sectors = self._sectors_from_params(params)
        current_sector = None

        if base is not None and len(base) > 1:
            points = base[:, :2]
            segments = np.stack((points[:-1], points[1:]), axis=1)
            waypoint_scaling = np.ones(len(points) - 1)
            for index, sector in enumerate(sectors):
                start = max(0, sector['start'])
                end = min(len(waypoint_scaling), sector['end'] + 1)
                waypoint_scaling[start:end] = sector['scaling']
                midpoint = min(len(points) - 1, max(0, (sector['start'] + sector['end']) // 2))
                self.track_axis.text(
                    points[midpoint, 0], points[midpoint, 1], str(index),
                    fontsize=9, weight='bold', ha='center', va='center',
                )
            collection = LineCollection(
                segments,
                cmap='turbo',
                linewidths=4.0,
                array=waypoint_scaling,
            )
            collection.set_clim(0.0, max(float(params.get('global_limit', 1.0)), 0.01))
            self.track_axis.add_collection(collection)
            self.track_axis.autoscale()
            self.track_axis.set_aspect('equal', adjustable='datalim')
            self.track_axis.set_title('Track sectors colored by scaling')
            self.track_axis.set_xlabel('x [m]')
            self.track_axis.set_ylabel('y [m]')
            self.track_axis.grid(True, alpha=0.2)

            ego = snapshot['ego']
            if ego is not None:
                closest = int(np.argmin(np.sum(np.square(points - ego), axis=1)))
                current_sector = sector_for_index(closest, sectors)
                self.track_axis.plot(ego[0], ego[1], 'ko', markersize=8, label='ego')
            if self._selected_sector is not None and self._selected_sector < len(sectors):
                sector = sectors[self._selected_sector]
                start = max(0, sector['start'])
                end = min(len(points), sector['end'] + 1)
                self.track_axis.plot(
                    points[start:end, 0], points[start:end, 1],
                    color='white', linewidth=7, alpha=0.8,
                )
                self.track_axis.plot(
                    points[start:end, 0], points[start:end, 1],
                    color='black', linewidth=2,
                )

            indices = np.arange(len(base))
            raw_scaling = np.ones(len(base), dtype=float)
            for sector in sectors:
                start = max(0, sector['start'])
                end = min(len(raw_scaling), sector['end'] + 1)
                raw_scaling[start:end] = sector['scaling']
            raw_speed = base[:, 3] * raw_scaling
            self.speed_axis.plot(
                indices, base[:, 3], label='base target', linewidth=1.5
            )
            self.speed_axis.plot(
                indices, raw_speed, label='raw sector target',
                linewidth=1.2, linestyle='--', alpha=0.8,
            )
            if scaled is not None and len(scaled) == len(base):
                self.speed_axis.plot(indices, scaled[:, 3], label='final smoothed target', linewidth=2.0)
            for index, sector in enumerate(sectors):
                self.speed_axis.axvline(sector['start'], color='gray', alpha=0.25)
                self.speed_axis.text(sector['start'], 0.02, f'S{index}', transform=self.speed_axis.get_xaxis_transform())
            smoothing_state = 'ON' if params.get('smoothing_enabled', False) else 'OFF'
            self.speed_axis.set_title(
                f'Target speed profile - distance smoothing {smoothing_state}'
            )
            self.speed_axis.set_xlabel('Waypoint index')
            self.speed_axis.set_ylabel('Speed [m/s]')
            self.speed_axis.grid(True, alpha=0.25)
            self.speed_axis.legend(loc='upper right')
        else:
            self.track_axis.text(0.5, 0.5, 'Waiting for /global_waypoints', ha='center', va='center')
            self.track_axis.set_axis_off()
            self.speed_axis.set_axis_off()

        self.current_sector_label.setText(
            f'Current sector: {current_sector if current_sector is not None else "--"}'
        )
        self.canvas.draw_idle()

    def _refresh_ui(self):
        snapshot = self.ros_node.snapshot()
        self._refresh_ticks += 1
        if not snapshot['params'] and self._refresh_ticks % 8 == 0:
            self.ros_node.request_refresh()
        self.status_label.setText(snapshot['status'])
        params = snapshot['params']
        sector_count = int(params.get('n_sectors', 0))
        if params and self._runtime_baseline is None:
            self._runtime_baseline = dict(params)
        if sector_count != self._loaded_sector_count:
            self._load_table(params)
        elif snapshot['parameter_revision'] != self._last_parameter_revision and params:
            # Preserve in-progress edits unless the runtime parameter set changed.
            runtime_values = self._sectors_from_params(params)
            for row, sector in enumerate(runtime_values):
                scaling = self.table.cellWidget(row, 3)
                clearances = self.table.cellWidget(row, 4)
                if not scaling.hasFocus():
                    scaling.setValue(sector['scaling'])
                if not clearances.hasFocus():
                    clearances.setText(sector['score_candidate_clearances'])
            if not self.global_limit.hasFocus():
                self.global_limit.setValue(float(params.get('global_limit', 1.0)))
            if not self.smoothing_enabled.hasFocus():
                self.smoothing_enabled.setChecked(
                    bool(params.get('smoothing_enabled', False))
                )
            if not self.transition_distance.hasFocus():
                self.transition_distance.setValue(
                    float(params.get('transition_distance_m', 4.0))
                )
        if snapshot['revision'] != self._last_revision:
            self._draw_plot(snapshot)
            self._last_revision = snapshot['revision']
        self._last_parameter_revision = snapshot['parameter_revision']


def main(args=None):
    rclpy.init(args=args)
    ros_node = DashboardRosNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(ros_node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    app = QApplication(sys.argv)
    window = SpeedSectorDashboard(ros_node)
    window.show()
    exit_code = app.exec_()

    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()
    spin_thread.join(timeout=1.0)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
