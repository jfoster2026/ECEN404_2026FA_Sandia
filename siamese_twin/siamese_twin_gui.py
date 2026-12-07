"""Desktop GUI for the Siamese twin waveform model.

    python siamese_twin_gui.py

* Model a held-out test: trains on the other 20 shots and compares the
  prediction with the measured waveform.
* Run all tests: leave-one-out scores for every shot, exportable to CSV.
* New conditions: trains on all 21 shots and predicts an unmeasured waveform.
"""
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import siamese_twin as model_lib
from siamese_twin import WINDOWS, WINDOW_LABELS, encode

NAVY, INK, MUTED, BG = '#152e4d', '#233c57', '#62758c', '#edf2f7'
MEASURED, PREDICTED = '#426b9a', '#d26828'
FONT = 'Segoe UI'


def pct(value):
    return f'{value:.2f} %' if np.isfinite(value) else '—'


def load_text(ohm):
    return '1 MΩ' if ohm >= 1e6 else f'{ohm:g} Ω'


class SiameseTwinApp:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.result = None
        self.batch = None
        self.busy = False
        self.events = Queue()
        self.view = tk.StringVar(root, value='prompt')
        self.shot = tk.StringVar(root)
        self.details = tk.StringVar(root)
        self.status = tk.StringVar(root, value='Loading measured waveforms...')
        self.cards = {key: (tk.StringVar(root, value='—'), tk.StringVar(root, value=''))
                      for key in ('early', 'prompt', 'full', 'model')}
        self.inputs = {key: tk.StringVar(root, value=value) for key, value in
                       (('dose_rate', '5e10'), ('bias_v', '5.25'), ('load_ohm', '81.3'), ('pcd_fwhm_ns', '41'))}
        self._build()
        root.after(75, self._poll)
        self._work(model_lib.SiameseTwin, 'loaded')

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = self.root
        root.title('Siamese Twin Waveform Model')
        width, height = min(1220, root.winfo_screenwidth()-80), min(840, root.winfo_screenheight()-120)
        root.geometry(f'{width}x{height}')
        root.minsize(980, 660)
        root.configure(background=BG)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', font=(FONT, 10), padding=(12, 8))
        style.configure('Accent.TButton', background='#2463a6', foreground='white')
        style.map('Accent.TButton', background=[('disabled', '#a6b4c5'), ('active', '#174b85')])
        style.configure('Toolbutton', font=(FONT, 10), padding=(12, 6))
        style.map('Toolbutton', background=[('selected', '#2463a6'), ('active', '#dce6f1')],
                  foreground=[('selected', 'white')])
        style.configure('Treeview', font=(FONT, 10), rowheight=24)
        style.configure('Treeview.Heading', font=(FONT, 10, 'bold'))

        header = tk.Frame(root, background=NAVY, padx=24, pady=10)
        header.pack(fill='x')
        tk.Label(header, text='Siamese twin waveform model', font=(FONT, 18, 'bold'),
                 background=NAVY, foreground='white').pack(anchor='w')
        tk.Label(header, text='SMAJ400A diode response to pulsed radiation · kernel ridge regression on pairs of tests',
                 font=(FONT, 10), background=NAVY, foreground='#c9daed').pack(anchor='w', pady=(3, 0))

        footer = tk.Frame(root, background='#e1e9f2', padx=18, pady=8)
        footer.pack(side='bottom', fill='x')
        self.progress = ttk.Progressbar(footer, mode='indeterminate', length=140)
        self.progress.pack(side='right')
        tk.Label(footer, textvariable=self.status, font=(FONT, 9), background='#e1e9f2',
                 foreground=INK, anchor='w').pack(side='left', fill='x', expand=True)

        content = tk.Frame(root, background=BG, padx=16, pady=10)
        content.pack(fill='both', expand=True)
        side = tk.Frame(content, background='white', padx=18, pady=14, width=270)
        side.pack(side='left', fill='y', padx=(0, 14))
        side.pack_propagate(False)
        self._section(side, 'HELD-OUT TEST')
        self.selector = ttk.Combobox(side, textvariable=self.shot, state='disabled', font=(FONT, 11))
        self.selector.pack(fill='x', pady=(8, 8))
        self.selector.bind('<<ComboboxSelected>>', lambda event: self._show_details())
        tk.Label(side, textvariable=self.details, font=(FONT, 10), justify='left',
                 background='white', foreground=INK).pack(anchor='w')
        self.run_button = ttk.Button(side, text='Model selected test', style='Accent.TButton',
                                     command=self.run_selected, state='disabled')
        self.run_button.pack(fill='x', pady=(10, 4))
        tk.Label(side, text='Trains on the other 20 tests; the selected test is never seen.',
                 font=(FONT, 9), background='white', foreground=MUTED, wraplength=230,
                 justify='left').pack(anchor='w')

        tk.Frame(side, height=1, background='#e1e7ee').pack(fill='x', pady=12)
        self._section(side, 'NEW CONDITIONS')
        form = tk.Frame(side, background='white')
        form.pack(fill='x', pady=(8, 0))
        for row, (key, label) in enumerate((('dose_rate', 'Dose rate (rad/s)'), ('bias_v', 'Bias (V)'),
                                            ('load_ohm', 'Load (Ω)'), ('pcd_fwhm_ns', 'Pulse width (ns)'))):
            tk.Label(form, text=label, font=(FONT, 9), background='white', foreground=INK).grid(
                row=row, column=0, sticky='w', pady=2)
            ttk.Entry(form, textvariable=self.inputs[key], width=10).grid(row=row, column=1, sticky='e', pady=2)
        form.columnconfigure(0, weight=1)
        self.predict_button = ttk.Button(side, text='Predict waveform', command=self.run_new, state='disabled')
        self.predict_button.pack(fill='x', pady=(10, 4))
        tk.Label(side, text='Trains on all 21 tests. The nearest measured test is drawn for reference.',
                 font=(FONT, 9), background='white', foreground=MUTED, wraplength=230,
                 justify='left').pack(anchor='w')

        main = tk.Frame(content, background=BG)
        main.pack(side='left', fill='both', expand=True)
        actions = tk.Frame(main, background=BG)
        actions.pack(fill='x', pady=(0, 10))
        self.all_button = ttk.Button(actions, text='Run all tests', command=self.run_all, state='disabled')
        self.all_button.pack(side='left')
        tk.Label(actions, text='Leave-one-out validation over every shot', font=(FONT, 9),
                 background=BG, foreground=MUTED).pack(side='left', padx=10)
        self.save_button = ttk.Button(actions, text='Save waveform CSV', command=self.save_waveform, state='disabled')
        self.save_button.pack(side='right')

        cards = tk.Frame(main, background=BG)
        cards.pack(fill='x', pady=(0, 12))
        for key, title in (('early', 'First 200 ns NRMSE'), ('prompt', 'Prompt NRMSE'),
                           ('full', 'Full waveform NRMSE'), ('model', 'Selected kernel')):
            card = tk.Frame(cards, background='white', padx=15, pady=6)
            card.pack(side='left', fill='x', expand=True, padx=(0, 6))
            value, note = self.cards[key]
            tk.Label(card, text=title, background='white', foreground=MUTED, font=(FONT, 9)).pack(anchor='w')
            tk.Label(card, textvariable=value, background='white', foreground=NAVY,
                     font=(FONT, 15, 'bold')).pack(anchor='w')
            tk.Label(card, textvariable=note, background='white', foreground=MUTED, font=(FONT, 9)).pack(anchor='w')

        plot = tk.Frame(main, background='white')
        plot.pack(fill='both', expand=True)
        controls = tk.Frame(plot, background='white', padx=10, pady=6)
        controls.pack(side='top', fill='x')
        toggle = ttk.Frame(controls)
        toggle.pack(side='right')
        for window in WINDOWS:
            ttk.Radiobutton(toggle, text=WINDOW_LABELS[window], value=window, variable=self.view,
                            style='Toolbutton', command=self._draw).pack(side='left')
        self.figure = Figure(figsize=(9, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        toolbar = NavigationToolbar2Tk(self.canvas, plot, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self._message('Loading measured waveforms...')

    @staticmethod
    def _section(parent, text):
        tk.Label(parent, text=text, font=(FONT, 9, 'bold'), background='white',
                 foreground='#45607e').pack(anchor='w')

    # ----------------------------------------------------------------- workers
    def _work(self, operation, event):
        self.busy = True
        self._sync_buttons()
        self.progress.start(12)

        def run():
            try:
                self.events.put((event, operation()))
            except Exception as error:  # Shown to the user in a dialog.
                self.events.put(('error', str(error)))
        Thread(target=run, daemon=True).start()

    def _poll(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == 'progress':
                    self.status.set(payload)
                    continue
                self.busy = False
                self.progress.stop()
                getattr(self, f'_on_{event}')(payload)
                self._sync_buttons()
        except Empty:
            pass
        self.root.after(75, self._poll)

    def _sync_buttons(self):
        ready = self.model is not None and not self.busy
        for button in (self.run_button, self.predict_button, self.all_button):
            button.configure(state='normal' if ready else 'disabled')
        self.selector.configure(state='readonly' if ready else 'disabled')
        self.save_button.configure(state='normal' if ready and self.result else 'disabled')

    # ----------------------------------------------------------------- actions
    def run_selected(self):
        shot = int(self.shot.get())
        self.status.set(f'Training on the other tests; test {shot} is held out...')
        self._work(lambda: self.model.held_out(shot), 'held_out')

    def run_new(self):
        try:
            values = {key: float(var.get()) for key, var in self.inputs.items()}
        except ValueError:
            messagebox.showerror('Invalid conditions', 'Enter a number in every field.', parent=self.root)
            return
        if values['dose_rate'] <= 0 or values['load_ohm'] <= 0 or values['pcd_fwhm_ns'] <= 0:
            messagebox.showerror('Invalid conditions', 'Dose rate, load and pulse width must be positive.',
                                 parent=self.root)
            return
        self.status.set('Training on all 21 tests...')
        self._work(lambda: self.model.predict_new(**values), 'new')

    def run_all(self):
        report = lambda text: self.events.put(('progress', f'Leave-one-out: {text}'))
        self._work(lambda: self.model.leave_one_out(progress=report), 'batch')

    def _on_loaded(self, model):
        self.model = model
        shots = [str(shot) for shot in model.conditions.shot_id]
        self.selector.configure(values=shots)
        self.shot.set(shots[0])
        self._show_details()
        self.status.set(f'{len(shots)} SMAJ400A tests loaded. Choose a test and click Model selected test.')
        self._message('Select a test, then click “Model selected test”.')

    def _on_held_out(self, result):
        self.result = dict(result, kind='held_out')
        for window in WINDOWS:
            score = result['scores'][window]
            self.cards[window][0].set(pct(score['nrmse_pct']))
            self.cards[window][1].set(f"R²: {score['r2']:.3f}")
        self._set_model_card(result)
        self.status.set(f"Test {result['shot_id']} complete. Trained on {len(result['training_shots'])} other tests.")
        self._draw()

    def _on_new(self, result):
        conditions = pd.DataFrame([result['conditions']])
        distance = np.sum((encode(self.model.conditions)[:, :5]-encode(conditions)[:, :5])**2, axis=1)
        nearest = int(self.model.conditions.shot_id.iloc[int(np.argmin(distance))])
        self.result = dict(result, kind='new', nearest=nearest)
        for window in WINDOWS:
            self.cards[window][0].set('—')
            self.cards[window][1].set('no measurement')
        self._set_model_card(result)
        self.status.set(f'Predicted a new waveform. Nearest measured test: {nearest}.')
        self._draw()

    def _on_batch(self, table):
        self.batch = table
        means = [np.sqrt(np.mean(table[f'{window}_nrmse_pct']**2)) for window in WINDOWS]
        self.status.set('All tests complete. Average (RMS) NRMSE: ' + ' | '.join(
            f'{WINDOW_LABELS[w]} {m:.2f}%' for w, m in zip(WINDOWS, means)))
        self._show_batch(table)

    def _on_error(self, text):
        self.status.set('Unable to finish.')
        messagebox.showerror('Siamese twin model', text, parent=self.root)

    def _set_model_card(self, result):
        self.cards['model'][0].set(result['kernel'].replace(':', ' ℓ='))
        self.cards['model'][1].set(f"ridge penalty α = {result['alpha']:g}")

    def _show_details(self):
        row = self.model.conditions.set_index('shot_id').loc[int(self.shot.get())]
        self.details.set(f'Dose rate    {row.dose_rate:.3g} rad/s\nBias            {row.bias_v:g} V\n'
                         f'Load           {load_text(row.load_ohm)}\nPulse width {row.pcd_fwhm_ns:g} ns')

    # ---------------------------------------------------------------- plotting
    def _message(self, text):
        self.figure.clear()
        axis = self.figure.add_subplot()
        axis.set_axis_off()
        axis.text(.5, .5, text, ha='center', va='center', fontsize=13, color=MUTED, transform=axis.transAxes)
        self.canvas.draw_idle()

    def _draw(self):
        result = self.result
        if result is None:
            return
        view = self.view.get()
        self.figure.clear()
        self.figure.set_layout_engine('constrained')
        axis = self.figure.add_subplot()
        time = result['time']
        curves = []
        if result['kind'] == 'held_out':
            curves.append((result['actual'], 'Measured', MEASURED, '-'))
            title = f"Test {result['shot_id']} held out"
            score = result['scores'][view]
            subtitle = f"{WINDOW_LABELS[view]} | NRMSE {score['nrmse_pct']:.2f}% | R² {score['r2']:.3f}"
        else:
            wave = self.model.waves[result['nearest']]
            curves.append((np.interp(time, wave.time_ns, wave.actual_v), f"Nearest measured test ({result['nearest']})",
                           '#9aa8b8', ':'))
            c = result['conditions']
            title = 'New conditions'
            subtitle = (f"{c['dose_rate']:.3g} rad/s · {c['bias_v']:g} V · {load_text(c['load_ohm'])} · "
                        f"{c['pcd_fwhm_ns']:g} ns")
        curves.append((result['predicted'], 'Siamese prediction', PREDICTED, '--'))
        for values, label, color, line in curves:
            axis.plot(time, values, line, color=color, label=label, linewidth=1.6)
        start, end = WINDOWS[view]
        if np.isfinite(start):
            axis.set_xlim(start, end)
            inside = (time >= start) & (time <= end)
            values = np.concatenate([v[inside] for v, *_ in curves])
            values = values[np.isfinite(values)]
            if values.size:
                margin = max(np.ptp(values)*.08, .01)
                axis.set_ylim(values.min()-margin, values.max()+margin)
        axis.set_title(f'{title}\n{subtitle}', fontsize=11)
        axis.set_xlabel('Time from PCD peak (ns)')
        axis.set_ylabel('Diode output (V)')
        axis.grid(alpha=.25)
        axis.legend(loc='upper right')
        self.canvas.draw_idle()

    # ----------------------------------------------------------------- results
    def _show_batch(self, table):
        window = tk.Toplevel(self.root)
        window.title(f'Leave-one-out results · {len(table)} tests')
        window.geometry('980x640')
        window.transient(self.root)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill='both', expand=True)
        top = ttk.Frame(frame)
        top.pack(fill='x', pady=(0, 10))
        ttk.Label(top, text='Each test predicted by a model trained on the other 20 tests',
                  font=(FONT, 11)).pack(side='left')
        ttk.Button(top, text='Download CSV', command=lambda: self.save_batch(window)).pack(side='right')
        columns = [('shot_id', 'Test', 80), ('early_nrmse_pct', 'First 200 ns NRMSE (%)', 160),
                   ('prompt_nrmse_pct', 'Prompt NRMSE (%)', 130), ('full_nrmse_pct', 'Full NRMSE (%)', 120),
                   ('prompt_r2', 'Prompt R²', 90), ('prompt_peak_error_pct', 'Prompt peak error (%)', 150),
                   ('kernel', 'Kernel', 100), ('alpha', 'α', 60)]
        tree = ttk.Treeview(frame, columns=[c for c, *_ in columns], show='headings')
        scroll = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        for key, heading, width in columns:
            tree.heading(key, text=heading)
            tree.column(key, width=width, anchor='w' if key in ('shot_id', 'kernel') else 'e')
        tree.tag_configure('mean', background='#e1e9f2', font=(FONT, 10, 'bold'))
        fmt = lambda key, value: (f'{value:.3f}' if isinstance(value, float) and key != 'alpha' else str(value))
        for row in table.to_dict('records'):
            tree.insert('', 'end', values=[fmt(key, row[key]) for key, *_ in columns])
        # Error columns average as root-mean-square (as in the report); R² as a plain mean.
        means = {key: (table[key].mean() if key.endswith('r2') else np.sqrt(np.mean(table[key]**2)))
                 for key, *_ in columns[1:6]}
        tree.insert('', 'end', tags=('mean',), values=['Average', *(f'{means[k]:.3f}' for k, *_ in columns[1:6]), '', ''])

    def save_batch(self, parent):
        path = filedialog.asksaveasfilename(parent=parent, defaultextension='.csv',
                                            initialfile='siamese_twin_leave_one_out.csv',
                                            filetypes=[('CSV files', '*.csv')])
        if path:
            self.batch.to_csv(path, index=False)
            self.status.set(f'Saved {path}')

    def save_waveform(self):
        result = self.result
        name = f"{result['shot_id']}_siamese_waveform.csv" if result['kind'] == 'held_out' else 'new_conditions_waveform.csv'
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension='.csv', initialfile=name,
                                            filetypes=[('CSV files', '*.csv')])
        if not path:
            return
        data = dict(time_ns=result['time'], predicted_v=result['predicted'])
        if result['kind'] == 'held_out':
            data['measured_v'] = result['actual']
        pd.DataFrame(data).to_csv(path, index=False)
        self.status.set(f'Saved {path}')


def main():
    root = tk.Tk()
    SiameseTwinApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
