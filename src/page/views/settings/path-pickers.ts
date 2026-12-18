// Choosing files and folders for settings through the desktop app's dialog.
import { addPoolModel } from '../../store/actions/gpu-pool-models.ts';
import { pickPath, saveSettings } from '../../store/actions/settings.ts';
import { getState, update } from '../../store/store.ts';
import { saveCluster, showStatusMessage } from '../gpu-pool/pool-controls.ts';
import { $ } from '../../components/dom.ts';
import { fillSettings, showSettingsStatus } from './settings-form.ts';

const LOCAL_MODEL_SELECT_MAP = {
  'c-pipeline_draft_select': { inputId: 'c-pipeline_draft_dir', setting: 'pipeline_draft_dir' },
  'c-cluster_model_select': { inputId: 'c-cluster_model', setting: 'cluster_model' },
};

async function applyPickedPath(target, value) {
  target.value = value;
  const clusterKey = target.dataset.clusterSetting;
  if (clusterKey) {
    if (clusterKey === 'pipeline_model_dir' && value) {
      addPoolModel(value, $<HTMLSelectElement>('pool-add-swarm')?.value || getState().node?.settings?.pipeline_swarm || 'auto');
      update({ selectedKey: `pool:${value}`, selectedPoolRepo: value });
      $('pool-add-bar').hidden = true;
    }
    await saveCluster({ [clusterKey]: value });
    return;
  }
  if (target.id === 's-models_dir') {
    try {
      await saveSettings({ models_dir: value });
      fillSettings();
      showSettingsStatus(value ? 'Models folder updated' : 'Using default models folder', 'ok');
    } catch (err) {
      showSettingsStatus(Object.values(err.errors ?? {}).join('; ') || err.message, 'err');
    }
    return;
  }
  target.dispatchEvent(new Event('input', { bubbles: true }));
}

// Wires this view's controls; app.ts calls it once, in page order.
export function mountPathPickers() {
  for (const [selectId, { inputId, setting }] of Object.entries(LOCAL_MODEL_SELECT_MAP)) {
    $(selectId).addEventListener('change', e => {
      const val = (e.target as HTMLSelectElement).value.trim();
      $<HTMLInputElement>(inputId).value = val;
      saveCluster({ [setting]: val });
    });
  }

  document.addEventListener('click', async e => {
    const pickBtn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-pick-target]');
    if (pickBtn) {
      const target = $<HTMLInputElement>(pickBtn.dataset.pickTarget);
      if (!target) return;
      const prevText = pickBtn.textContent;
      pickBtn.disabled = true;
      pickBtn.textContent = 'Opening…';
      try {
        const extensions = pickBtn.dataset.pickExt ? pickBtn.dataset.pickExt.split(',').map(s => s.trim()).filter(Boolean) : [];
        const defaultPath = target.value.trim() || (target.id === 's-models_dir' ? (getState().node?.models_dir ?? '') : '');
        const res = await pickPath({
          kind: pickBtn.dataset.pickKind || 'directory',
          title: pickBtn.dataset.pickTitle || '',
          default_path: defaultPath,
          extensions,
        });
        if (!res?.canceled && res?.path) {
          await applyPickedPath(target, res.path);
        }
      } catch (err) {
        if (target.dataset.clusterSetting) showStatusMessage(err.message, 'err');
        else showSettingsStatus(err.message, 'err');
      } finally {
        pickBtn.disabled = false;
        pickBtn.textContent = prevText;
      }
      return;
    }
    const clearBtn = (e.target as HTMLElement).closest<HTMLElement>('[data-clear-target]');
    if (clearBtn) {
      const target = $(clearBtn.dataset.clearTarget);
      if (!target) return;
      await applyPickedPath(target, '');
    }
  });
}
