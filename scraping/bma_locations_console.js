// Export the camera list from bmatraffic.com as CSV, exactly as the site has it (no filtering, no filled-in values).
// How to use: open http://www.bmatraffic.com in Chrome, open the Console (Cmd+Option+J), paste this file, press Enter.
// Saves bmatraffic_locations.csv to Downloads. Python equivalent for the pipeline: scraping/cameras.py
const cols = ['camera_id', 'name_th', 'name_en', 'direction_th', 'direction_en', 'lat', 'lon', 'stream_ip', 'icon'];
const esc = v => `"${String(v).replace(/"/g, '""')}"`;
const csv = [cols, ...locations].map(r => r.map(esc).join(',')).join('\n');
const a = document.createElement('a');
a.href = URL.createObjectURL(new Blob(['﻿' + csv], {type: 'text/csv'}));
a.download = 'bmatraffic_locations.csv';
a.click();
console.log(locations.length, 'cameras saved');
