// Lulu's Little Mischief (@LuluLittleMischief) — the channel's uploader.
// Runs as a Google Apps Script project on the channel's own Google account (lululittlemischief@gmail.com) and touches
// no other channel. Every 30 minutes it reads the newest finished Short from the public out branch of
// Mizainsa/lulu-shorts (written by .github/workflows/lulu.yml) and publishes it on this channel exactly once:
// public, in its series playlist, with the episode's question as the channel's first comment.
// As a web app (doGet) it also serves the channel's own public numbers (views, likes, comments per Short) as JSON,
// which the engine reads to learn what works. Needs the YouTube Data API v3 advanced service (identifier: YouTube).
// Run setup() once.
var RAW = 'https://raw.githubusercontent.com/Mizainsa/lulu-shorts/out/';
var MAX_AGE_HOURS = 48;

function setup() {
  ScriptApp.getProjectTriggers().forEach(function (t) { ScriptApp.deleteTrigger(t); });
  ScriptApp.newTrigger('publishLatest').timeBased().everyMinutes(30).create();
  var msg = publishLatest();
  Logger.log(msg);
  Logger.log(JSON.stringify(stats_()).slice(0, 500));
  return msg;
}

function prop_(k) { return PropertiesService.getScriptProperties().getProperty(k); }
function setProp_(k, v) { PropertiesService.getScriptProperties().setProperty(k, v); }

function fetch_(name) {
  var r = UrlFetchApp.fetch(RAW + name + '?t=' + Date.now(), {muteHttpExceptions: true, followRedirects: true});
  if (r.getResponseCode() === 404) return null;
  if (r.getResponseCode() !== 200) throw new Error(name + ': HTTP ' + r.getResponseCode());
  return r;
}

function hex_(bytes) {
  return bytes.map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

function tags_(list) {
  var out = [], total = 0;
  (list || []).forEach(function (t) {
    t = String(t).replace(/^#/, '').replace(/[<>,]/g, '').trim();
    if (!t || total + t.length + 1 > 450) return;
    out.push(t);
    total += t.length + 1;
  });
  return out;
}

/** The playlist of a series, made on first use. */
function playlist_(key, name) {
  if (!key || !name) return null;
  var map = JSON.parse(prop_('PLAYLISTS') || '{}');
  if (map[key]) return map[key];
  var p = YouTube.Playlists.insert({
    snippet: {title: String(name).slice(0, 150), description: 'Every episode of ' + name + " on Lulu's Little Mischief.",
              defaultLanguage: 'en'},
    status: {privacyStatus: 'public'}
  }, 'snippet,status');
  map[key] = p.id;
  setProp_('PLAYLISTS', JSON.stringify(map));
  return p.id;
}

/** Put a video in a playlist unless it is already there. */
function addToPlaylist_(pl, vid) {
  var there = YouTube.PlaylistItems.list('id', {playlistId: pl, videoId: vid, maxResults: 1}).items || [];
  if (there.length) return;
  YouTube.PlaylistItems.insert({snippet: {playlistId: pl, resourceId: {kind: 'youtube#video', videoId: vid}}},
                               'snippet');
}

/** Playlist additions that failed right after an upload (YouTube sometimes refuses a brand-new video) are tried
 *  again on every run, up to 12 times. */
function retryPlaylists_() {
  var queue = JSON.parse(prop_('PENDING_PLAYLIST') || '[]');
  if (!queue.length) return;
  var left = [];
  queue.forEach(function (q) {
    try { addToPlaylist_(q.pl, q.vid); } catch (err) {
      q.tries = (q.tries || 0) + 1;
      if (q.tries < 12) left.push(q);
    }
  });
  setProp_('PENDING_PLAYLIST', JSON.stringify(left));
}

function publishLatest() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) return 'busy';
  try {
    try { retryPlaylists_(); } catch (err) { /* next run tries again */ }
    var m = fetch_('meta.json');
    if (!m) return 'no Short yet';
    var meta = JSON.parse(m.getContentText());
    var done = JSON.parse(prop_('UPLOADED') || '[]');
    if (done.indexOf(meta.sha256) >= 0) return 'already published: ' + meta.title;
    var ageHours = (Date.now() - new Date(meta.made_at).getTime()) / 3600000;
    if (ageHours > MAX_AGE_HOURS) return 'too old to publish: ' + meta.title;
    var v = fetch_('short.mp4');
    if (!v) return 'video not there yet';
    var blob = v.getBlob().setContentType('video/mp4').setName('short.mp4');
    if (hex_(Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, blob.getBytes())) !== meta.sha256) {
      return 'the video and its details do not match yet (GitHub cache); next try in 30 minutes';
    }
    var resource = {
      snippet: {
        title: String(meta.title).slice(0, 100),
        description: String(meta.description || '').slice(0, 4900),
        tags: tags_(meta.tags),
        categoryId: '23',
        defaultLanguage: 'en',
        defaultAudioLanguage: 'en'
      },
      status: {privacyStatus: 'public', selfDeclaredMadeForKids: false, containsSyntheticMedia: false, embeddable: true}
    };
    var res = YouTube.Videos.insert(resource, 'snippet,status', blob);
    done.unshift(meta.sha256);
    setProp_('UPLOADED', JSON.stringify(done.slice(0, 300)));
    var link = 'https://youtube.com/shorts/' + res.id;
    setProp_('LAST_PUBLISHED', JSON.stringify({title: meta.title, id: res.id, link: link, at: new Date().toISOString()}));
    var notes = [];
    var pl = null;
    try {
      pl = playlist_(meta.series, meta.series_name);
      if (pl) addToPlaylist_(pl, res.id);
    } catch (err) {
      notes.push('playlist (will retry): ' + (err.message || err));
      if (pl) {
        var queue = JSON.parse(prop_('PENDING_PLAYLIST') || '[]');
        queue.push({pl: pl, vid: res.id, tries: 0});
        setProp_('PENDING_PLAYLIST', JSON.stringify(queue));
      }
    }
    try {
      if (meta.comment) {
        YouTube.CommentThreads.insert({snippet: {videoId: res.id,
          topLevelComment: {snippet: {textOriginal: String(meta.comment).slice(0, 500)}}}}, 'snippet');
      }
    } catch (err) { notes.push('comment: ' + (err.message || err)); }
    if (notes.length) setProp_('LAST_ERROR', JSON.stringify({at: new Date().toISOString(), text: notes.join(' | ')}));
    return 'published: ' + meta.title + ' ' + link + (notes.length ? ' (' + notes.join('; ') + ')' : '');
  } catch (err) {
    setProp_('LAST_ERROR', JSON.stringify({at: new Date().toISOString(), text: String(err.message || err)}));
    throw err;
  } finally {
    lock.releaseLock();
  }
}

/** The channel's own public numbers: the newest 50 uploads with views, likes and comments. */
function stats_() {
  var ch = YouTube.Channels.list('contentDetails,statistics', {mine: true}).items[0];
  var uploads = ch.contentDetails.relatedPlaylists.uploads;
  var items = YouTube.PlaylistItems.list('contentDetails', {playlistId: uploads, maxResults: 50}).items || [];
  var ids = items.map(function (i) { return i.contentDetails.videoId; });
  var videos = ids.length ? (YouTube.Videos.list('snippet,statistics', {id: ids.join(',')}).items || []) : [];
  return {
    at: new Date().toISOString(),
    channel: {subscribers: Number(ch.statistics.subscriberCount || 0), views: Number(ch.statistics.viewCount || 0),
              videos: Number(ch.statistics.videoCount || 0)},
    shorts: videos.map(function (x) {
      return {id: x.id, title: x.snippet.title, published: x.snippet.publishedAt,
              views: Number(x.statistics.viewCount || 0), likes: Number(x.statistics.likeCount || 0),
              comments: Number(x.statistics.commentCount || 0)};
    })
  };
}

function doGet() {
  var out;
  try {
    var cache = CacheService.getScriptCache();
    var hit = cache.get('STATS');
    out = hit || JSON.stringify(stats_());
    if (!hit) cache.put('STATS', out, 1800);
  } catch (err) {
    out = JSON.stringify({error: String(err.message || err)});
  }
  return ContentService.createTextOutput(out).setMimeType(ContentService.MimeType.JSON);
}
