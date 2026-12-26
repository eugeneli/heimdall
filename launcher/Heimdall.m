// Heimdall.app for the Mac: puts the app's code and Python into ~/Library/Application Support/Heimdall, shows the setup that setup_mac.py does
// there (first start, or something is missing), then becomes the app itself: the window's Python runs in this process, so the Dock and the
// menu bar say Heimdall. The .app never changes. Built by tools/build_mac.py.
#import <Cocoa/Cocoa.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <signal.h>
#import <sys/file.h>
#import <sys/xattr.h>

static NSString *Root, *Res; static NSURL *Me;                                    // Me: this program, also after the .app was moved
static NSColor *rgb(int r, int g, int b) { return [NSColor colorWithSRGBRed:r / 255. green:g / 255. blue:b / 255. alpha:1]; }
static NSString *in(NSString *p) { return [Root stringByAppendingPathComponent:p]; }
static NSString *text(NSString *f) { return [NSString stringWithContentsOfFile:f encoding:NSUTF8StringEncoding error:nil] ?: @""; }

// the window's Python, in this process. Does not come back
static int window(int argc, char **argv) {
    void *lib = dlopen(in(@"python/lib/libpython3.13.dylib").fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL);
    int (*run)(int, char **) = lib ? dlsym(lib, "Py_BytesMain") : NULL;
    if (!run) { fprintf(stderr, "Python: %s\n", dlerror()); return 1; }
    char *a[64]; int n = 0;
    a[n++] = strdup(in(@"python/bin/python3").fileSystemRepresentation); a[n++] = "-I"; a[n++] = "-X"; a[n++] = "utf8"; a[n++] = strdup(in(@"app/upscaler_gui.py").fileSystemRepresentation);
    for (int i = 2; i < argc && n < 63; i++) a[n++] = argv[i];
    a[n] = NULL; return run(n, a);
}

// starts over as the window: a fresh process image, but the same app to macOS. Comes back only if that fails
static void become(int argc, char **argv) {
    char me[4096]; uint32_t size = sizeof me; _NSGetExecutablePath(me, &size); if (Me.path) strlcpy(me, Me.path.fileSystemRepresentation, sizeof me);
    char *a[64]; int n = 0; a[n++] = me; a[n++] = "--window";
    for (int i = 1; i < argc && n < 63; i++) if (strncmp(argv[i], "-psn", 4)) a[n++] = argv[i];
    a[n] = NULL; execv(me, a); perror("execv");
}

// is a render going on without a window? Its files must stay as they are
static BOOL rendering(void) {
    NSTask *t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/usr/bin/pgrep"]; t.arguments = @[@"-f", in(@"app/gui/full.py")]; t.standardOutput = [NSPipe pipe];
    if (![t launchAndReturnError:nil]) return NO;
    [t waitUntilExit]; return t.terminationStatus == 0;
}

// is the window open (another copy of the app)? It holds this lock (upscaler_gui.py)
static BOOL opened(void) {
    int f = open(in(@"data/window.lock").fileSystemRepresentation, O_RDWR); if (f < 0) return NO;
    BOOL held = flock(f, LOCK_EX | LOCK_NB) != 0; close(f); return held;
}

// copies what is newer in the .app ("app" and "python", each with a stamp that says which build it is). nil or what went wrong
static NSString *unpack(void) {
    NSFileManager *fm = NSFileManager.defaultManager; NSError *e = nil;
    if (![fm createDirectoryAtPath:Root withIntermediateDirectories:YES attributes:nil error:&e]) return e.localizedDescription;
    for (NSString *what in @[@"python", @"app"]) {
        NSString *stamp = [what stringByAppendingString:@"/stamp"], *to = in(what), *part = [to stringByAppendingString:@".part"];
        if ([text(in(stamp)) isEqual:text([Res stringByAppendingPathComponent:stamp])]) continue;
        if (rendering()) return nil;                                              // next time
        if (opened()) return @"Heimdall is open. Quit it, then try again.";
        [fm removeItemAtPath:part error:nil];
        if (![fm copyItemAtPath:[Res stringByAppendingPathComponent:what] toPath:part error:&e]) return e.localizedDescription;
        for (NSString *f in [fm enumeratorAtPath:part]) removexattr([part stringByAppendingPathComponent:f].fileSystemRepresentation, "com.apple.quarantine", XATTR_NOFOLLOW);   // (macOS asked about the app itself)
        [fm removeItemAtPath:to error:nil];
        if (![fm moveItemAtPath:part toPath:to error:&e]) return e.localizedDescription;
    }
    return nil;
}

@interface Bar : NSView
@property (nonatomic) double value; @property (nonatomic) BOOL busy;
@end
@implementation Bar { NSTimer *tick; double t; }
- (void)viewDidMoveToWindow { if (!tick) tick = [NSTimer scheduledTimerWithTimeInterval:.03 repeats:YES block:^(NSTimer *x) { self->t += .015; if (self.busy) self.needsDisplay = YES; }]; }
- (void)drawRect:(NSRect)d {
    NSRect r = self.bounds; double w = r.size.width; [[NSBezierPath bezierPathWithRoundedRect:r xRadius:3 yRadius:3] addClip]; [rgb(46, 46, 54) set]; NSRectFill(r); [rgb(226, 176, 74) set];
    if (_busy) NSRectFill(NSMakeRect(fmod(t, 1.25) * w - w / 4, 0, w / 4, r.size.height)); else NSRectFill(NSMakeRect(0, 0, w * MAX(0, MIN(1, _value)), r.size.height));
}
- (void)setValue:(double)v { _value = v; _busy = NO; self.needsDisplay = YES; }
@end

@interface Setup : NSObject <NSApplicationDelegate, NSWindowDelegate>
@end
@implementation Setup {
    int argc; char **argv; NSWindow *win; NSTextField *step, *detail; Bar *bar; NSButton *go, *stop; NSTask *job; NSMutableArray *seen; double got, lastD, lastT; NSString *base; NSMutableArray *files; BOOL unpacked;
}
- (instancetype)initWith:(int)c args:(char **)v { self = [super init]; argc = c; argv = v; files = [NSMutableArray new]; return self; }

- (NSTextField *)label:(NSRect)r size:(double)s bold:(BOOL)b color:(NSColor *)c {
    NSTextField *l = [NSTextField wrappingLabelWithString:@""]; l.frame = r; l.font = b ? [NSFont systemFontOfSize:s weight:NSFontWeightSemibold] : [NSFont systemFontOfSize:s]; l.textColor = c; l.selectable = NO;
    [win.contentView addSubview:l]; return l;
}
- (NSButton *)button:(NSString *)t x:(double)x action:(SEL)a { NSButton *b = [NSButton buttonWithTitle:t target:self action:a]; b.frame = NSMakeRect(x, 18, 108, 32); [win.contentView addSubview:b]; return b; }

- (void)applicationDidFinishLaunching:(NSNotification *)n {
    win = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 520, 262) styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable backing:NSBackingStoreBuffered defer:NO];
    win.title = @"Heimdall"; win.delegate = self; win.releasedWhenClosed = NO; win.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua]; win.backgroundColor = rgb(22, 22, 26);
    NSImageView *logo = [NSImageView imageViewWithImage:[NSImage imageNamed:NSImageNameApplicationIcon]]; logo.frame = NSMakeRect(24, 190, 54, 54); [win.contentView addSubview:logo];
    [self label:NSMakeRect(90, 203, 400, 28) size:20 bold:YES color:NSColor.whiteColor].stringValue = @"Heimdall";
    step = [self label:NSMakeRect(28, 134, 464, 38) size:13.5 bold:NO color:rgb(236, 236, 240)]; bar = [[Bar alloc] initWithFrame:NSMakeRect(28, 126, 464, 6)]; [win.contentView addSubview:bar];
    detail = [self label:NSMakeRect(28, 58, 464, 60) size:12 bold:NO color:rgb(150, 150, 160)];
    go = [self button:@"Download" x:392 action:@selector(begin)]; go.keyEquivalent = @"\r"; stop = [self button:@"Close" x:392 action:@selector(close)];
    [self start]; [win center]; [win makeKeyAndOrderFront:nil]; [NSApp activateIgnoringOtherApps:YES];
}
- (void)start {
    [self offer:nil]; bar.hidden = YES; step.stringValue = @"Starting…"; detail.stringValue = @"";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ NSString *e = unpack(); dispatch_async(dispatch_get_main_queue(), ^{ if (e) [self fail:e]; else { self->unpacked = YES; [self plan]; } }); });
}
- (void)application:(NSApplication *)a openFiles:(NSArray<NSString *> *)f { [files addObjectsFromArray:f]; [a replyToOpenOrPrint:NSApplicationDelegateReplySuccess]; }
- (void)offer:(NSString *)t { go.hidden = !t; if (t) go.title = t; NSRect r = stop.frame; r.origin.x = t ? 280 : 392; stop.frame = r; }

// setup_mac.py; each JSON line goes to `line`, both blocks run in the window's thread
- (void)run:(NSString *)mode line:(void (^)(NSDictionary *))line end:(void (^)(void))end {
    NSTask *t = job = [NSTask new]; NSPipe *out = [NSPipe pipe]; t.executableURL = [NSURL fileURLWithPath:in(@"python/bin/python3")]; t.arguments = @[@"-I", @"-X", @"utf8", in(@"app/mac/setup_mac.py"), mode];
    t.standardOutput = out; t.standardInput = NSFileHandle.fileHandleWithNullDevice; NSError *e = nil;
    if (![t launchAndReturnError:&e]) { [self fail:e.localizedDescription]; return; }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSMutableData *rest = [NSMutableData new]; NSData *d, *nl = [NSData dataWithBytes:"\n" length:1];
        while ((d = out.fileHandleForReading.availableData).length) {
            [rest appendData:d]; NSRange r;
            while ((r = [rest rangeOfData:nl options:0 range:NSMakeRange(0, rest.length)]).location != NSNotFound) {
                NSDictionary *m = [NSJSONSerialization JSONObjectWithData:[rest subdataWithRange:NSMakeRange(0, r.location)] options:0 error:nil];
                [rest replaceBytesInRange:NSMakeRange(0, r.location + 1) withBytes:NULL length:0];
                if ([m isKindOfClass:NSDictionary.class]) dispatch_async(dispatch_get_main_queue(), ^{ line(m); });
            }
        }
        [t waitUntilExit]; dispatch_async(dispatch_get_main_queue(), end);
    });
}

- (void)plan {
    __block NSDictionary *last = nil;
    [self run:@"plan" line:^(NSDictionary *m) { last = m; } end:^{
        NSString *ev = last[@"ev"];
        if ([ev isEqual:@"ready"]) [self launch];
        else if ([ev isEqual:@"need"] && [last[@"check"] boolValue]) [self begin];
        else if ([ev isEqual:@"need"]) {
            BOOL pk = [last[@"packages"] intValue] > 0, fs = [last[@"files"] count] > 0;
            self->step.stringValue = [NSString stringWithFormat:@"Heimdall needs to download its %@ (%.1f GB) before it can start.", pk && fs ? @"models and components" : pk ? @"components" : @"models", [last[@"gb"] doubleValue]];
            self->detail.textColor = rgb(150, 150, 160); self->detail.stringValue = @"Then it prepares itself for this Mac, once. That takes about 3 minutes."; [self offer:@"Download"];
        } else [self fail:last[@"text"] ?: @"Heimdall's setup couldn't start. Download Heimdall again."];
    }];
}

// download speed over the last 8 s, and the time left for everything still to come
- (NSString *)speed:(double)d of:(double)t after:(double)after {
    if (t != lastT || d < lastD) { lastT = t; lastD = d; } else { got += d - lastD; lastD = d; }        // a new file: start counting from here
    double now = NSProcessInfo.processInfo.systemUptime; [seen addObject:@[@(now), @(got)]]; while (seen.count > 1 && now - [seen[0][0] doubleValue] > 8) [seen removeObjectAtIndex:0];
    double span = now - [seen[0][0] doubleValue], rate = span < 2 ? 0 : (got - [seen[0][1] doubleValue]) / span; if (rate <= 0) return @"";
    double left = (t - d + after) / rate; int min = ceil(left / 60);
    return [NSString stringWithFormat:@"  ·  %.1f MB/s  ·  %@", rate / 1e6, left < 60 ? @"under a minute left" : min < 60 ? [NSString stringWithFormat:@"%d min left", min] : [NSString stringWithFormat:@"%d h %d min left", min / 60, min % 60]];
}

- (void)begin {
    if (!unpacked) { [self start]; return; }                                      // ("Try again" after a full disk)
    seen = [NSMutableArray new]; got = lastD = lastT = 0; base = @""; [self offer:nil]; stop.title = @"Cancel"; bar.hidden = NO; bar.busy = YES; detail.stringValue = @""; detail.textColor = rgb(150, 150, 160);
    __block NSString *err = nil; __block BOOL ready = NO;
    [self run:@"run" line:^(NSDictionary *m) {
        NSString *ev = m[@"ev"];
        if ([ev isEqual:@"step"]) { self->step.stringValue = m[@"text"]; self->detail.stringValue = self->base = @""; self->bar.busy = YES; }
        else if ([ev isEqual:@"text"]) { self->detail.stringValue = self->base = m[@"text"]; self->bar.busy = m[@"busy"] != nil; self->bar.needsDisplay = YES; }
        else if ([ev isEqual:@"share"]) self->bar.value = [m[@"done"] doubleValue] / [m[@"total"] doubleValue];
        else if ([ev isEqual:@"bytes"]) {
            double d = [m[@"done"] doubleValue], t = [m[@"total"] doubleValue]; self->bar.value = t > 0 ? d / t : 0;
            NSString *size = t > 2e8 ? [NSString stringWithFormat:@"%.1f of %.1f GB", d / 1e9, t / 1e9] : [NSString stringWithFormat:@"%.0f of %.0f MB", d / 1e6, t / 1e6];
            self->detail.stringValue = [NSString stringWithFormat:@"%@  ·  %@%@", self->base, size, m[@"after"] ? [self speed:d of:t after:[m[@"after"] doubleValue]] : @""];
        }
        else if ([ev isEqual:@"ready"]) ready = YES;
        else if ([ev isEqual:@"error"]) err = m[@"text"];
    } end:^{ if (ready) [self launch]; else [self fail:err ?: [@"Setup stopped unexpectedly. Details are in " stringByAppendingString:in(@"data/setup.log")]]; }];
}

- (void)fail:(NSString *)t { bar.hidden = YES; step.stringValue = @"Setup stopped"; detail.textColor = rgb(240, 140, 120); detail.stringValue = t; [self offer:@"Try again"]; stop.title = @"Close"; }
- (void)launch {
    char *a[64]; int n = 0; for (int i = 0; i < argc && n < 40; i++) a[n++] = argv[i];
    for (NSString *f in files) if (n < 60) a[n++] = strdup(f.fileSystemRepresentation);
    become(n, a); [self fail:@"Heimdall can't find itself. Quit it and open it again."];
}
- (void)close { [win performClose:nil]; }
- (void)windowWillClose:(NSNotification *)n { [NSApp terminate:nil]; }
- (void)applicationWillTerminate:(NSNotification *)n { if (job.running) { kill(-job.processIdentifier, SIGTERM); [job terminate]; } }      // pip and the downloads too; parts go on next time
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        NSURL *s = [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask][0]; const char *other = getenv("HEIMDALL_ROOT");       // (another folder: for tests)
        Root = other ? @(other) : [s.path stringByAppendingPathComponent:@"Heimdall"]; Res = NSBundle.mainBundle.resourcePath; Me = NSBundle.mainBundle.executableURL.fileReferenceURL;
        if (argc > 1 && !strcmp(argv[1], "--window")) return window(argc, argv);
        NSApplication *app = NSApplication.sharedApplication; app.activationPolicy = NSApplicationActivationPolicyRegular;
        NSMenu *bar = [NSMenu new], *m = [NSMenu new]; NSMenuItem *i = [NSMenuItem new]; [m addItemWithTitle:@"Quit Heimdall" action:@selector(terminate:) keyEquivalent:@"q"]; i.submenu = m; [bar addItem:i]; app.mainMenu = bar;
        Setup *d = [[Setup alloc] initWith:argc args:argv]; app.delegate = d; [app run];
    }
    return 0;
}
